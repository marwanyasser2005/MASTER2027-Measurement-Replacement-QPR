"""The 32 selected M2 circuits with a noisy N = 12 simulation: how many are at zero angles, how many pass at nonzero angles, and what can be said about
their noisy behavior without using ideal equivalence. Usage: python verification/selected_noisy_circuits.py REPO"""
import os
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"          # small matrices, one thread is fastest
import collections, contextlib, io, itertools, json, os, sys, time
import numpy as np
REPO = sys.argv[1]; T0 = time.time(); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(REPO, "study"), os.path.join(REPO, "replication")]
with contextlib.redirect_stdout(io.StringIO()): import proposition_2 as P2
pairs = P2.pairs; pz = lambda x: abs(np.sin(x)) < 1e-9; hf = lambda x: abs(np.cos(x)) < 1e-9; D = {}
for f, n, g in itertools.product(("XXZ", "ISING"), (8, 10, 12), range(64)): D[f, n, g] = json.load(open(os.path.join(REPO, "study", "raw", f"{f}_{n}_{g:02d}.json")))
def kind(p):
    if not np.any(p): return "zero angles"
    if all(pz(p[i]) for i in (0, 1, 3, 4)): return "passing, only theta3 nonzero" if not any(p[i] for i in (0, 1, 3, 4)) else "passing (a), other multiples of pi"
    return "passing (b)" if hf(p[1]) and hf(p[3]) and all(pz(p[i]) for i in (0, 2, 4)) else "not passing"
print("== 1. Classes"); c = collections.Counter(kind(np.array(r["res"]["M2"]["p"])) for r in D.values()); print("all 384 selected M2 circuits:", dict(c)); N16 = [(f, 12, g) for f in ("XXZ", "ISING") for g in range(16)]; cl = {k: kind(np.array(D[k]["res"]["M2"]["p"])) for k in N16}
assert all("selected M2" in D[k]["noise"] for k in N16) and sum("selected M2" in r["noise"] for k, r in D.items() if k[1] == 12) == 32
for k in ("zero angles", "passing, only theta3 nonzero", "not passing"): m = [x for x in N16 if cl[x] == k]; print(f"noisy N = 12 circuits, {k}: {len(m)} (XXZ {sum(x[0] == 'XXZ' for x in m)}, Ising {sum(x[0] == 'ISING' for x in m)})")
nine = [k for k in N16 if cl[k] == "passing, only theta3 nonzero"]; TH = sorted({D[k]["res"]["M2"]["p"][2] for k in nine}); assert len(nine) == 9 and sum(v == "zero angles" for v in cl.values()) == 14 and sum(v == "not passing" for v in cl.values()) == 9 and not any("other multiples" in v or "(b)" in v for v in (kind(np.array(r["res"]["M2"]["p"])) for r in D.values())); print("theta3 / pi of the nine:", {f"{f} {g}": round(D[f, n, g]["res"]["M2"]["p"][2] / np.pi, 4) for f, n, g in nine})
print("== 2. Exact noisy effects: theta1 = theta2 = theta4 = theta5 = 0 and theta3 arbitrary against zero angles (same faults, readout and preparation flips)")
def effects(N, q, th, p, r, prep):                                # all 2^N noisy outcome effects, by backward evolution of dense operators
    E = np.zeros((2**N, 2**N, 2**N), complex); i = np.arange(2**N); E[i, i, i] = 1; b = lambda w: (i >> (N - 1 - w)) & 1
    fl = lambda E, m, v: (1 - v) * E + v * E[:, i ^ m][:, :, i ^ m]
    for w in range(N): E = (1 - r) * E + r * E[i ^ (1 << (N - 1 - w))]                                # readout: outcomes are relabeled
    def fault(E, a, c):
        o = (1 - p) * E
        for x, z in itertools.product(range(4), repeat=2):
            if x or z: m = (x >> 1) * (1 << (N - 1 - a)) | (x & 1) * (1 << (N - 1 - c)); s = (-1.) ** ((z >> 1) * b(a) + (z & 1) * b(c)); F = E * s[None, :, None] * s[None, None]; o = o + p / 15 * F[:, i ^ m][:, :, i ^ m]
        return o
    for g in reversed(P2.m2(N, q)):
        if len(g) == 2: E = fault(E, *g); j = i ^ (b(g[0]) << (N - 1 - g[1])); E = E[:, j][:, :, j]       # the fault acts after the CNOT
        elif th[g[1]]: U = P2.emb(N, {g[2]: np.cos(th[g[1]]/2) * P2.M["I"] - 1j * np.sin(th[g[1]]/2) * P2.M[g[0]]}); E = U.conj().T @ E @ U
    for w in range(N): E = fl(E, 1 << (N - 1 - w), prep)
    return E
rng = np.random.default_rng(3); z = np.zeros(5)
for N in (4, 6):
    d = 0; e0 = {(q, p): effects(N, q, z, p, .02, .01) for q in (0, 1) for p in (0., .05)}
    for t3 in TH + [1.234]: d = max([d] + [np.abs(effects(N, q, np.array([0, 0, t3, 0, 0]), p, .02, .01) - e0[q, p]).max() for q, p in e0])
    assert d < 1e-12; t = rng.uniform(-3, 3, 5); print(f"N={N}: largest difference over all {2**N} effects, both views, p = 0 and 0.05: {d:.1e} | a random setting for comparison: {np.abs(effects(N, 0, t, .05, .02, .01) - e0[0, .05]).max():.3f}")
print("== 3. The simulator of the study at N = 12: same random numbers, theta3 as selected or zero")
from study import trajectories, ground, XOR
S = np.stack([ground("XXZ", 12, 1.02), ground("ISING", 12, .97)]); eq = tot = 0
for t3 in TH:
    for q in (0, 1):
        for p in (0., .05): A, B = (trajectories(S, np.array([0, 0, t, 0, 0]), q, p, (100,), np.random.default_rng([9, q])) for t in (t3, 0.)); eq += (A == B).sum(); tot += A.size
print(f"identical outcomes: {eq} of {tot} noisy copies"); assert eq == tot
print("== 4. Ideal equivalence alone is not enough: zero-angle M2 and its ideal classical replacement (direct Z, then the XOR map)")
for N in (4, 6):
    X = np.abs(P2.dense(P2.m2(N, 0), N, z))**2; L = np.eye(2**N)[:, XOR(N, 0)]; L = L if np.allclose(L, X) else L.T; R = np.eye(1); [R := np.kron(R, [[.98, .02], [.02, .98]]) for _ in range(N)]; inv = np.unique(P2.F6(N, 0).round(9), axis=0, return_inverse=True)[1].ravel(); C = np.zeros((inv.max() + 1, 2**N)); C[inv, np.arange(2**N)] = 1
    assert np.abs(C@X-C@L).max() < 1e-12 and .5*np.abs(C@R@X-C@L@R).sum(0).max() > .01
    print(f"N={N}: total variation of the feature laws, worst basis input: ideal {.5*np.abs(C@X-C@L).sum(0).max():.1e}, with 2% readout flips in both {.5*np.abs(C@R@X-C@L@R).sum(0).max():.3f}")
print("== 5. Scores by class, selected M2 minus Full Z at 16 copies (descriptive, groups too small and too unbalanced to compare)")
for k in ("zero angles", "passing, only theta3 nonzero", "not passing"):
    for f in ("XXZ", "ISING"):
        v = np.array([np.array(D[x]["noise"]["selected M2"]) - D[x]["noise"]["direct Full Z"] for x in N16 if cl[x] == k and x[0] == f]); print(f"{k:29s} {f:5s} n={len(v):2d}  p=0 {v[:, 0].mean():+.3f}  p=0.05 {v[:, 4].mean():+.3f}")
print(f"done, {time.time()-T0:.0f} s")
