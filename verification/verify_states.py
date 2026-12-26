"""Checks every ground state used by the study (384 grids x 64 states) against independent references."""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ[v] = "1"
REPO = sys.argv[1]; sys.path.insert(0, os.path.join(REPO, "replication"))
import numpy as np, replicate as rep; from multiprocessing import Pool
def apply_H(fam, N, g, v):                                  # H v written from the Pauli definition, not from replicate.ground
    T = v.reshape((2,)*N); out = np.zeros_like(T)
    X = lambda T, i: np.flip(T, i)
    def Z(T, i): s = [1]*N; s[i] = 2; return T*np.array([1., -1.]).reshape(s)
    for i in range(N):
        j = (i+1) % N; zz = Z(Z(T, i), j)
        if fam == "XXZ": xx = X(X(T, i), j); out = out + xx - Z(Z(xx, i), j) + g*zz    # YY = -(ZZ)(XX) on two sites
        else: out = out - zz - g*X(T, i)
    return out.reshape(-1)
def ising_exact(N, h): return -sum(np.sqrt(1+h*h+2*h*np.cos((2*k+1)*np.pi/N)) for k in range(N))
def job(a):
    fam, N, grid = a; r1 = np.random.default_rng([3001, N, grid, fam == "XXZ"]); r2 = np.random.default_rng([3002, N, grid, fam == "XXZ"])
    dev = np.concatenate([r1.uniform(.35, .70, 16), r1.uniform(1.30, 1.65, 16)]); d = np.exp(r2.uniform(np.log(.015), np.log(.25), 32)); fin = np.where(np.repeat([0, 1], 16) == 0, 1-d, 1+d)
    m = [0., 0., 0., 0.]
    for g in (*dev, *fin):
        v = rep.ground(fam, N, g); Hv = apply_H(fam, N, g, v); E = v@Hv; m[0] = max(m[0], np.linalg.norm(Hv-E*v)); m[1] = max(m[1], abs(v@v-1))
        if fam == "ISING": m[2] = max(m[2], abs(E-ising_exact(N, g))); m[3] = max(m[3], abs(v@v[::-1]-1))      # spin-flip parity +1
        else: b = rep.spins(N).sum(1); m[2] = max(m[2], np.abs(v[b != 0]).max(initial=0)); m[3] = max(m[3], abs(abs(v@v[::-1])-1))
    return (fam, N), m
if __name__ == "__main__":
    n12 = int(sys.argv[2]) if len(sys.argv) > 2 else 64; J = [(f, N, g) for f in ("XXZ", "ISING") for N in (8, 10, 12) for g in range(n12 if N == 12 else 64)]
    with Pool(4) as p: R = p.map(job, J, chunksize=2)
    for k in sorted({r[0] for r in R}): M = np.max([r[1] for r in R if r[0] == k], 0); print(k, "states", 64*sum(r[0] == k for r in R), "| max residual |Hv-Ev| %.1e | norm error %.1e |" % (M[0], M[1]), ("max energy error against free fermions %.1e | max parity error %.1e" if k[0] == "ISING" else "amplitude outside the zero-magnetization sector %.1e | spin-flip symmetry error %.1e") % (M[2], M[3]))
    # is the XXZ sector ground state the global ground state, and is it separated from the next level?
    from scipy.sparse.linalg import eigsh, LinearOperator
    for N in (8, 10):
        for g in (.35, .75, 1., 1.25, 1.65):
            L = LinearOperator((2**N,)*2, matvec=lambda v: apply_H("XXZ", N, g, np.ravel(v)), dtype=float); w = np.sort(eigsh(L, k=3, which="SA", return_eigenvectors=False)); v = rep.ground("XXZ", N, g); print("XXZ N=%d Delta=%.2f global E0 %.8f sector E0 %.8f gap %.4f" % (N, g, w[0], v@apply_H("XXZ", N, g, v), w[1]-w[0]))
