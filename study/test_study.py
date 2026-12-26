"""Trajectory simulator against exact references."""
from study import *
rng = np.random.default_rng(0); N = 4; D = 16; S = rng.normal(size=(1, D)); S /= np.linalg.norm(S); p = rng.uniform(-3, 3, 5); M = 400000
h = lambda y: np.bincount(np.ravel(y), minlength=D) / np.size(y); flip = lambda r: np.array([[np.prod([r if (a ^ b) >> k & 1 else 1-r for k in range(N)]) for b in range(D)] for a in range(D)])
for q in (0, 1):
    a = h(trajectories(S, p, q, 0., (M,), rng, 0., 0.)); assert np.abs(a - probs(S, "M2", p, q)[0]).max() < .004                     # noiseless
    a = h(trajectories(S, p, q, 0., (M,), rng, 0., .1)); assert np.abs(a - flip(.1) @ probs(S, "M2", p, q)[0]).max() < .004              # readout only
    a = h(trajectories(S, np.zeros(5), q, .3, (M,), rng)); b = h(noisy(draw(probs(S, "Z", None, 0), (M,), rng), N, rng, q, .3)); assert np.abs(a-b).max() < .005  # zero angles, all faults
# nonzero angles with Pauli faults: exact density matrix
import itertools
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis")); from m2_audit import one as emb, cnot
Pl = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]; pf = .2
for q in (0, 1):
    rho = np.outer(S[0], S[0]).astype(complex); ap = lambda U, r: U @ r @ U.conj().T
    def ch(r, a, b): return (1-pf)*r + pf/15*sum(ap(emb(Pl[i], a, N) @ emb(Pl[j], b, N), r) for i, j in itertools.product(range(4), repeat=2) if i+j)
    for a, b in pairs(N, q): rho = ap(cnot(a, b, N) @ emb(RY(p[1]), b, N) @ emb(RY(p[0]), a, N), rho); rho = ap(emb(RZ(p[2]), b, N), ch(rho, a, b))
    for a, b in pairs(N, 1-q): rho = ap(cnot(b, a, N) @ emb(RY(p[3]), a, N), rho); rho = ap(emb(RX(p[4]), b, N), ch(rho, b, a))
    a = h(trajectories(S, p, q, pf, (M,), rng, 0., 0.)); d = np.abs(a - np.diag(rho).real).max(); print("view", q, "max deviation from exact density matrix", round(d, 5)); assert d < .004
print("tests ok")
