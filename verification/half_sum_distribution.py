"""Distribution of the unclipped half-sum of Eq. (3) for uniformly random M2 angles, N=4, larger of the two views, 40,000 settings in ten samples of 4,000."""
import sys, numpy as np
sys.argv = [sys.argv[0], sys.argv[1], "x"]; R = sys.argv[1]; sys.path.insert(0, R+"/replication"); from replicate import F6, pairs, one, RY, RX, RZ, cn
N = 4; INV = [np.unique(F6(N, q).round(9), axis=0, return_inverse=True)[1].ravel() for q in (0, 1)]
def half(p, q):
    X = np.eye(16, dtype=complex)
    for a, b in pairs(N, q): X = one(one(X, RY(p[0]), a, N), RY(p[1]), b, N)[:, cn(N, a, b)]; X = one(X, RZ(p[2]), b, N)
    for a, b in pairs(N, 1-q): X = one(X, RY(p[3]), a, N)[:, cn(N, b, a)]; X = one(X, RX(p[4]), b, N)
    u = X.T; t = 0
    for s in range(INV[q].max()+1): e = u[INV[q] == s].conj().T @ u[INV[q] == s]; e -= np.diag(np.diag(e)); t += np.abs(np.linalg.eigvalsh(e)).max()
    return t/2
H = np.array([[max(half(p, 0), half(p, 1)) for p in np.random.default_rng([77, k]).uniform(-np.pi, np.pi, (4000, 5))] for k in range(10)])
for k in range(10): print(f"sample {k}: min {H[k].min():.3f}  median {np.median(H[k]):.3f}  below 1: {(H[k] < 1).sum()} of 4000")
print(f"all 40,000: median {np.median(H):.3f}, share below 1 {(H < 1).mean():.5f}, quantiles 1%/5%/95% {np.quantile(H, [.01, .05, .95]).round(2)}")
