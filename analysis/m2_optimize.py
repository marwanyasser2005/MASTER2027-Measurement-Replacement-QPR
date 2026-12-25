"""Continuous search for exact passes between grid points, and check of nonzero-angle passes."""
from multiprocessing import Pool
import numpy as np
from scipy.optimize import least_squares
from m2_audit import *
from m2_scan import layers, esum, offmax
N = 4; US = [layers(N, q) for q in (0, 1)]; INV = [feature_bins(N, q) for q in (0, 1)]; iu = np.triu_indices(2**N, 1)
def resid(p):
    r = []
    for q in (0, 1):
        U = US[q](p)
        for s in range(INV[q].max() + 1):
            V = U[INV[q] == s]; e = (V.conj().T @ V)[iu]; r += [e.real, e.imag]
    return np.concatenate(r)
def job(seed):
    x = np.random.default_rng(seed).uniform(0, 2*np.pi, 5)
    s = least_squares(resid, x, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=300)
    U = [US[q](s.x) for q in (0, 1)]
    off = max(np.abs(resid(s.x)).max(), 0); mono = all(np.all((np.abs(u) > 1e-4).sum(0) == 1) for u in U)
    return off, mono, s.x % (2*np.pi)
if __name__ == "__main__":
    with Pool(4) as pool: R = pool.map(job, range(1200), chunksize=20)
    ok = [r for r in R if r[0] < 1e-6]
    print("starts", len(R), "converged to exact pass", len(ok), "of which monomial", sum(r[1] for r in ok))
    print("smallest non-zero local residual", min(r[0] for r in R if r[0] >= 1e-6))
    for r in [r for r in ok if not r[1]][:10]: print("NONMONOMIAL", np.round(r[2]/np.pi, 4), r[0])
    typ = {}
    for r in ok:
        k = tuple("0" if abs(np.sin(a)) < 1e-3 else "pi/2" if abs(np.cos(a)) < 1e-3 else "free" for a in r[2]); typ[k] = typ.get(k, 0) + 1
    print("angle types (theta1..theta5, mod pi):", typ)
    for n in (4, 6, 8):
        p = np.array([0, np.pi/2, 0, np.pi/2, 0]); o = []
        for q in (0, 1):
            U = layers(n, q)(p); o.append((offmax(U, feature_bins(n, q)) < 1e-9, bool(monomial(U))))
        print("theta2=theta4=pi/2, N=%d pass/monomial per view" % n, o)
