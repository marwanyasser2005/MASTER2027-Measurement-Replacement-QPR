"""Equations (1)-(5) on random instances, the proof steps of the two circuit-specific propositions, and an independent check of the noise simulators."""
import sys, os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ[v] = "1"
REPO = sys.argv[1]; sys.path[:0] = [os.path.join(REPO, d) for d in ("study", "replication", "analysis")]
import numpy as np, itertools, study, replicate as rep, m2_audit as A
from scipy import stats
rng = np.random.default_rng(42); N = 4; D = 16
def bins(q): return A.feature_bins(N, q)
def rho(k=3): V = rng.normal(size=(D, k))+1j*rng.normal(size=(D, k)); M = V@V.conj().T; return M/np.trace(M).real
def effects(U, inv): return [U[inv == s].conj().T@U[inv == s] for s in range(inv.max()+1)]
print("== Equations (1), (2): random unitaries and random input states")
pos = nor = 0.
for _ in range(50):
    Q, _r = np.linalg.qr(rng.normal(size=(D, D))+1j*rng.normal(size=(D, D))); E = effects(Q, bins(0)); pos = min(pos, min(np.linalg.eigvalsh(e).min() for e in E)); nor = max(nor, np.abs(sum(E)-np.eye(D)).max()); d = np.array([np.diag(e).real for e in E]); assert d.min() > -1e-12 and np.allclose(d.sum(0), 1)
print("effects positive and complete: smallest eigenvalue %.1e, completeness error %.1e; diagonals form a column-stochastic K" % (pos, nor))
print("== Equations (3), (4): exact total variation against the bounds")
worst = -1; worstB = {2: -1, 3: -1}; ratio = 0
for t in range(400):
    q = t % 2; inv = bins(q); th = rng.uniform(-np.pi, np.pi, 6) if t % 4 else rng.normal(size=6)*10**rng.uniform(-6, -1); U = A.unitary(th, N, q); E = effects(U, inv); r = rho(1+t % 4)
    a = np.array([np.trace(r@e).real for e in E]); b = np.array([np.diag(e).real@np.diag(r).real for e in E]); tv = np.abs(a-b).sum()/2; eps = min(1, sum(np.abs(np.linalg.eigvalsh(e-np.diag(np.diag(e)))).max() for e in E)/2); worst = max(worst, tv-eps); ratio = max(ratio, tv/eps if eps > 1e-12 else 0)
    for B in (2, 3):
        pa, pb = a, b
        for _ in range(B-1): pa, pb = np.multiply.outer(pa, a), np.multiply.outer(pb, b)
        T = np.abs(pa-pb).sum()/2; worstB[B] = max(worstB[B], T-(1-(1-eps)**B)); assert 1-(1-eps)**B <= B*eps+1e-15 and T <= 1-(1-tv)**B+1e-12
print("max(TV - eps) = %.2e, max(TV_B - bound) for B=2,3: %s (nonpositive means the bound held in 400 instances) | largest TV/eps %.3f" % (worst, {k: "%.2e" % v for k, v in worstB.items()}, ratio))
e = A.eps(np.array([1e-5, 0, 0, 0, 0, 0]), 4, 0, bins(0)); print("theta1=1e-5: eps %.4e, 64-copy bound %.5f, B*eps %.5f | theta1=0.1: eps %.4f, 64-copy bound 1-%.1e" % (e, 1-(1-e)**64, 64*e, (x := A.eps(np.array([.1, 0, 0, 0, 0, 0]), 4, 0, bins(0))), (1-x)**64))
print("== Equation (5): uniqueness and normalization"); m = 0
for _ in range(100):
    R = np.eye(1); 
    for _ in range(N): p, q = rng.uniform(0, .4, 2); R = np.kron(R, [[1-p, q], [p, 1-q]])
    K = rng.dirichlet(np.ones(7), size=D).T; m = max(m, np.abs((K@R)@np.linalg.inv(R)-K).max()); Q = rng.dirichlet(np.ones(7), size=D).T; m = max(m, np.abs((Q@np.linalg.inv(R)).sum(0)-1).max())
print("K recovered from KA and columns of QA^-1 sum to one for any stochastic Q: max error %.1e (positivity is the only remaining condition)" % m)
print("== Off-diagonal targets: equality on basis inputs is not enough"); th = np.array([.7, 0, 0, 0, 0, 0]); U = A.unitary(th, N, 0); E = effects(U, bins(0)); v = np.zeros(D, complex); v[0] = v[8] = 2**-.5; print("basis inputs agree by construction, but for (|0000>+|1000>)/sqrt2 the bin probabilities differ by up to %.3f" % max(abs((v.conj()@x@v).real-(np.abs(v)**2@np.diag(x).real)) for x in E))
print("== QRNN block used in the proof")
for n in (4, 6, 8):
    for t in (.3, 1.1):
        S = np.eye(2**n); U = S.astype(complex)
        for k in range(n-1): U = rep.one(U, rep.RY(t), k, n)[:, rep.cn(n, k, k+1)][:, rep.cn(n, k+1, k)]
        U = U.T; z = rep.spins(n)[:, n-1]; V = (U.conj().T*z)@U; pat = [0]*n
        for j, i in enumerate(range(n-2, 0, -1)): pat[i] = 1 if j % 2 == 0 else 0
        idx = [int("".join(map(str, [b]+pat[1:])), 2) for b in (0, 1)]; B = V[np.ix_(idx, idx)].real; s = np.sign(B[0, 0]*np.cos(t)); print("  N=%d theta=%.1f block/sign" % (n, t), np.round(s*B, 6).tolist(), "expected", np.round([[np.cos(t), -np.sin(t)], [-np.sin(t), -np.cos(t)]], 6).tolist())
print("== Noise simulators against an exact density matrix written independently (N=6, study fault rates)")
n = 6; d = 2**n; S = rng.normal(size=(1, d)); S /= np.linalg.norm(S); I2 = np.eye(2); PX, PY, PZ = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
def emb(ops): o = np.eye(1); [o := np.kron(o, ops.get(w, I2)) for w in range(n)]; return o
def cnot(c, t): P0, P1 = np.diag([1, 0]), np.diag([0, 1]); return emb({c: P0})+emb({c: P1, t: PX})
def exact(th, q, p, prep, ro):
    r = np.outer(S[0], S[0]).astype(complex)
    for w in range(n): X = emb({w: PX}); r = (1-prep)*r+prep*X@r@X
    def dep(r, a, b): return (1-p)*r+p/15*sum((lambda O: O@r@O.conj().T)(emb({a: x, b: y})) for x, y in list(itertools.product((I2, PX, PY, PZ), repeat=2))[1:])
    ap = lambda U, r: U@r@U.conj().T
    for a in range(q, n, 2): b = (a+1) % n; r = ap(cnot(a, b)@emb({a: rep.RY(th[0]), b: rep.RY(th[1])}), r); r = ap(emb({b: rep.RZ(th[2])}), dep(r, a, b))
    for a in range(1-q, n, 2): b = (a+1) % n; r = ap(cnot(b, a)@emb({a: rep.RY(th[3])}), r); r = ap(emb({b: rep.RX(th[4])}), dep(r, a, b))
    P = np.diag(r).real
    for w in range(n): P = (1-ro)*P+ro*P[np.arange(d) ^ (1 << w)]
    return P
M = 300000
for name, th in (("random angles", rng.uniform(-np.pi, np.pi, 5)), ("zero angles", np.zeros(5))):
    for q in (0, 1):
        for p in (0., .05):
            P = exact(th, q, p, .01, .02); o = np.bincount(np.ravel(study.trajectories(S, th, q, p, (M,), rng)), minlength=d); line = "  %-13s view %d p=%.2f | trajectories: chi2 p-value %.3f, max deviation %.4f" % (name, q, p, stats.chisquare(o, M*P/P.sum()).pvalue, np.abs(o/M-P).max())
            if name == "zero angles": y = rep.noisy(rep.draw(rep.probs(S, "Z", None, 0), (M,), rng), n, rng, q, p); o = np.bincount(np.ravel(y), minlength=d); line += " | bit trajectories: chi2 p-value %.3f" % stats.chisquare(o, M*P/P.sum()).pvalue
            print(line)
print("== One changed prediction and macro-F1 (32 test states, 16 per label)")
f1 = lambda tp0, tp1: ((2*tp0/(2*tp0+(16-tp0)+(16-tp1)) if tp0 else 0)+(2*tp1/(2*tp1+(16-tp1)+(16-tp0)) if tp1 else 0))/2
ch = np.array([f1(a+1, b)-f1(a, b) for a in range(16) for b in range(17)]); near = np.array([f1(a+1, b)-f1(a, b) for a in range(6, 14) for b in range(6, 15)]); print("change from correcting one state: all tables %.4f to %.4f; when 6 to 14 of 16 are correct per label %.4f to %.4f; 1/32 = %.5f" % (ch.min(), ch.max(), near.min(), near.max(), 1/32))
