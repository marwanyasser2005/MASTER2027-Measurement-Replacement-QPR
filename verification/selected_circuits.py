"""Which selected M2 circuits are exactly replaceable? Post hoc and descriptive, from the stored angles only."""
import sys, os, json, numpy as np
REPO = sys.argv[1]; RAW = os.path.join(REPO, "study", "raw"); D = {}
for f in ("XXZ", "ISING"):
    for n in (8, 10, 12):
        for g in range(64): D[f, n, g] = json.load(open(os.path.join(RAW, f"{f}_{n}_{g:02d}.json")))
piz = lambda x: abs(np.sin(x)) < 1e-9; half = lambda x: abs(np.cos(x)) < 1e-9
def kind(p):
    if np.allclose(p, 0): return "zero"
    if all(piz(p[i]) for i in (0, 1, 3, 4)): return "family 1, not zero"
    if half(p[1]) and half(p[3]) and all(piz(p[i]) for i in (0, 2, 4)): return "family 2"
    return "no pass"
ci = lambda d: "%+.4f [%+.4f, %+.4f]" % (d.mean(), *np.quantile(d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1), [.025, .975])) if len(d) > 2 else "n=%d" % len(d)
K = ("zero", "family 1, not zero", "family 2", "no pass")
for m in ("M2", "M2 wide"):
    for f in ("XXZ", "ISING"):
        for n in (8, 10, 12):
            if m == "M2 wide" and n != 12: continue
            k = [kind(np.array(D[f, n, g]["res"][m]["p"])) for g in range(64)]; print(m.ljust(8), f.ljust(6), n, {x: k.count(x) for x in K}, "| exact passes", sum(x != "no pass" for x in k), "of 64", "| first 16 grids:", {x: k[:16].count(x) for x in K} if n == 12 else "")
print("\nprimary contrast split by selected circuit type (post hoc)")
for f in ("XXZ", "ISING"):
    for n in (8, 10, 12):
        d = np.array([D[f, n, g]["res"]["M2"]["Slow"]-D[f, n, g]["res"]["Full Z"]["Slow"] for g in range(64)]); x = np.array([D[f, n, g]["res"]["M2"]["Slow"]-D[f, n, g]["res"]["XOR split"]["Slow"] for g in range(64)]); k = np.array([kind(np.array(D[f, n, g]["res"]["M2"]["p"])) != "no pass" for g in range(64)])
        print(f, n, "| M2-Full Z: passing circuits", ci(d[k]), "n=%d" % k.sum(), "| others", ci(d[~k]), "n=%d" % (~k).sum(), "| M2-XOR split: passing", ci(x[k]), "| others", ci(x[~k]))
print("\nselected-angle noise split the same way")
for f in ("XXZ", "ISING"):
    for n in (8, 12):
        G = [g for g in range(64) if "selected M2" in D[f, n, g]["noise"]]; k = np.array([kind(np.array(D[f, n, g]["res"]["M2"]["p"])) != "no pass" for g in G]); A = np.array([D[f, n, g]["noise"]["selected M2"] for g in G]); B = np.array([D[f, n, g]["noise"]["direct Full Z"] for g in G])
        for i, p in ((0, "0"), (4, "0.05")): d = A[:, i]-B; print(f, n, "p =", p, "| all", ci(d), "n=%d" % len(d), "| nonpassing circuits only", ci(d[~k]), "n=%d" % (~k).sum(), "| passing", ci(d[k]), "n=%d" % k.sum())
