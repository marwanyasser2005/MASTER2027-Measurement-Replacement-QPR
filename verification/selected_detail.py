"""Cross-checks of the classification of selected circuits, and a look at what the nonpassing ones measure."""
import sys, os, json, numpy as np, collections
REPO = sys.argv[1]; sys.path.insert(0, os.path.join(REPO, "analysis")); from m2_scan import layers, offmax; from m2_audit import feature_bins
RAW = os.path.join(REPO, "study", "raw"); D = {(f, n, g): json.load(open(os.path.join(RAW, f"{f}_{n}_{g:02d}.json"))) for f in ("XXZ", "ISING") for n in (8, 10, 12) for g in range(64)}
piz = lambda x: abs(np.sin(x)) < 1e-9; half = lambda x: abs(np.cos(x)) < 1e-9
ok = lambda p: all(piz(p[i]) for i in (0, 1, 3, 4)) or (half(p[1]) and half(p[3]) and all(piz(p[i]) for i in (0, 2, 4)))
U = [layers(4, q) for q in (0, 1)]; I = [feature_bins(4, q) for q in (0, 1)]; bad = 0; n = 0; mn = 1
for r in D.values():
    for m in ("M2", "M2 wide"):
        if m in r["res"]:
            p = np.array(r["res"][m]["p"]); o = [offmax(U[q](p), I[q]) for q in (0, 1)]; n += 1; bad += (max(o) < 1e-9) != ok(p) or (min(o) < 1e-9) != ok(p); mn = min(mn, *(o if not ok(p) else [1]))
print("selected angle vectors", n, "| disagreements between Proposition 2 and the numerical certificate at N=4:", bad, "| smallest residual of a nonpassing one: %.3f" % mn)
c = {(f, N): sum(ok(np.array(D[f, N, g]["res"]["M2"]["p"])) for g in range(64)) for f in ("XXZ", "ISING") for N in (8, 10, 12)}; print("passing selected M2 circuits:", c, "total", sum(c.values()), "of 384")
z = {(f, N): sum(np.allclose(D[f, N, g]["res"]["M2"]["p"], 0) for g in range(64)) for f in ("XXZ", "ISING") for N in (8, 10, 12)}; print("exactly zero angles:", z, "total", sum(z.values()))
q = {(f, N): sum(piz(D[f, N, g]["res"]["QR"]["p"][0]) for g in range(64)) for f in ("XXZ", "ISING") for N in (8, 10, 12)}; print("passing selected QRNN circuits (theta in pi Z):", q, "total", sum(q.values()))
R = np.random.default_rng(0); ci = lambda d: "%+.4f [%+.4f, %+.4f]" % (d.mean(), *np.quantile(d[R.integers(0, len(d), (10000, len(d)))].mean(1), [.025, .975]))
A = lambda m: np.array([D[k]["res"][m]["Slow"] for k in D]); k = np.array([ok(np.array(D[x]["res"]["M2"]["p"])) for x in D]); d = A("M2")-A("XOR split"); print("pooled over the six settings, M2 minus XOR split: passing", ci(d[k]), "n=%d" % k.sum(), "| nonpassing", ci(d[~k]), "n=%d" % (~k).sum())
print("\nIsing N=8, nonpassing selected circuits: angles / pi and noise differences"); 
for g in range(64):
    r = D["ISING", 8, g]; p = np.array(r["res"]["M2"]["p"])
    if not ok(p): x = np.array(r["noise"]["selected M2"])-r["noise"]["direct Full Z"]; print(g, np.round(((p+np.pi) % (2*np.pi)-np.pi)/np.pi, 3), "diff p=0 %+.3f, p=.05 %+.3f | clean M2-FullZ %+.3f" % (x[0], x[4], r["noise"]["clean"]["M2"]-r["noise"]["clean"]["Full Z"]))
