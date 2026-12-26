"""Independent recomputation of every reported statistic from study/raw/. Does not import analyze.py.
Usage: python verify_statistics.py REPO [main.tex]   (with the paper source, Table I is compared as well)"""
import sys, os, json, re, hashlib, collections, itertools
import numpy as np
from scipy import stats
REPO, TEX = (sys.argv[1:]+[""])[:2]; RAW = os.path.join(REPO, "study", "raw"); FAM = ("XXZ", "ISING"); NS = (8, 10, 12); LAB = {"XXZ": "XXZ", "ISING": "Ising"}
print("== 1. Completeness"); files = sorted(os.listdir(RAW)); exp = {f"{f}_{n}_{g:02d}.json" for f in FAM for n in NS for g in range(64)}
print("files", len(files), "| expected set matches exactly:", set(files) == exp, "| other files:", sorted(set(files) - exp))
D = {}; h = collections.Counter()
for fn in files:
    t = open(os.path.join(RAW, fn)).read(); r = json.loads(t); D[r["family"], r["N"], r["grid"]] = r; h[hashlib.sha256(json.dumps(r["res"], sort_keys=True).encode()).hexdigest()] += 1; assert fn == f"{r['family']}_{r['N']}_{r['grid']:02d}.json"
print("labels inside files match file names: True | duplicated result blocks:", sum(v > 1 for v in h.values()))
par = {}
for f, n, g in D:
    a = np.random.default_rng([3001, n, g, f == "XXZ"]); dev = np.concatenate([a.uniform(.35, .70, 16), a.uniform(1.30, 1.65, 16)]); b = np.random.default_rng([3002, n, g, f == "XXZ"]); par[f, n, g] = (dev, np.exp(b.uniform(np.log(.015), np.log(.25), 32)))
allp = np.concatenate([np.concatenate(v) for v in par.values()]); print("physical parameters drawn:", len(allp), "| distinct:", len(np.unique(allp)), "| distinct grids:", len({v[0].tobytes() for v in par.values()}), "development,", len({v[1].tobytes() for v in par.values()}), "final")
METH = ("M2", "QR", "XOR split", "XOR shared", "XOR physics", "Full Z", "XZ")
for r in D.values():
    assert set(r["res"]) == set(METH) | ({"M2 wide"} if r["N"] == 12 else set())
    for m, v in r["res"].items(): assert abs(v["Slow"] - (.4*v["F"][0] + .35*v["F"][1] + .25*v["F"][2])) < 1e-12 and all(0 <= x <= 1 for x in v["F"]) and np.isfinite(v["F"]).all()
print("S_low equals 0.40 F4 + 0.35 F8 + 0.25 F16 in every file: True | methods present in every file: True")
A = lambda m, f, n: np.array([D[f, n, g]["res"][m]["Slow"] for g in range(64)])
tex = open(TEX).read() if os.path.exists(TEX) else ""
print("\n== 2. Table I (42 entries)"); T1 = {}; semax = 0
for m in METH:
    for f, n in itertools.product(FAM, NS): x = A(m, f, n); T1[m, f, n] = x.mean(); semax = max(semax, x.std(ddof=1)/8)
rows = {k.replace("/", ""): v for k, v in re.findall(r"\n(M2|QRNN|XOR split|XOR shared|XOR physics|Full Z|X/Z) & \d+ & [^&]+ & ([\d.& ]+)\\\\", tex)}; bad = []
for m in METH:
    pr = [x.strip() for x in rows.get({"QR": "QRNN"}.get(m, m), "").split("&")]
    for (f, n), p in zip(itertools.product(FAM, NS), pr):
        if p != "%.3f" % T1[m, f, n]: bad.append((m, f, n, p, T1[m, f, n]))
    print(f"{m:12s}", " ".join("%.4f" % T1[m, f, n] for f, n in itertools.product(FAM, NS)))
print(f"entries compared with the manuscript: {sum(len(v.split('&')) for v in rows.values())} | mismatches: {bad or 'none'}" if tex else "no paper source given, comparison with the printed table skipped", "| largest standard error %.5f" % semax)
near = [(m, f, n, round(v, 5)) for (m, f, n), v in T1.items() if abs(v*1000 % 1 - .5) < .02]; print("entries within 0.00002 of a rounding boundary:", near or "none")
print("\n== 3. Paired contrasts")
def boot(d, B=10000, seed=0): return d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
def bca(d, B=200000, seed=11, a=.05):
    b = boot(d, B, seed); m = d.mean(); z0 = stats.norm.ppf((b < m).mean()); j = np.array([np.delete(d, i).mean() for i in range(len(d))]); u = j.mean()-j; ac = (u**3).sum()/(6*(u**2).sum()**1.5)
    z = stats.norm.ppf([a/2, 1-a/2]); return np.quantile(b, stats.norm.cdf(z0+(z0+z)/(1-ac*(z0+z))))
def bigboot(d, seed, chunks=20):
    return np.quantile(np.concatenate([boot(d, 50000, [seed, c]) for c in range(chunks)]), [.025, .975])
C = [("M2", "Full Z", f, n) for f in FAM for n in NS] + [("M2 wide", "Full Z", f, 12) for f in FAM] + [("M2 wide", "M2", f, 12) for f in FAM] + [("M2", "XOR split", f, 12) for f in FAM] + [("XOR shared", "XOR split", f, 12) for f in FAM] + [("XOR physics", "XOR shared", f, 12) for f in FAM]
OUT = {}; print("contrast | mean | percentile bootstrap, 10,000, seed 0 (paper) | 1,000,000 resamples, other seed | BCa | t interval | margin delta* (paper method) | t statistic")
for a, b, f, n in C:
    d = A(a, f, n) - A(b, f, n); q = np.quantile(boot(d), [.025, .975]); Q = bigboot(d, 77); z = bca(d); se = d.std(ddof=1)/8; t = d.mean()+np.array([-1, 1])*stats.t.ppf(.975, 63)*se; ds = max(abs(q)); OUT[a, b, f, n] = dict(d=d, mean=d.mean(), q=q, Q=Q, z=z, t=t, se=se, ds=ds)
    print(f"{a} - {b}".ljust(26), LAB[f].ljust(5), n, "%+.5f" % d.mean(), "[%+.5f, %+.5f]" % tuple(q), "[%+.5f, %+.5f]" % tuple(Q), "[%+.5f, %+.5f]" % tuple(z), "[%+.5f, %+.5f]" % tuple(t), "%.5f" % ds, "t=%.2f" % (d.mean()/se))
print("\n== 4. Seed sensitivity of the closest primary decision (Ising, N=12, margin 0.03)")
d = OUT["M2", "Full Z", "ISING", 12]["d"]; lo = np.array([np.quantile(boot(d, 10000, s), .025) for s in range(1000)]); print("lower limit over 1,000 bootstrap seeds: min %.5f, median %.5f, max %.5f | seeds below -0.03: %d" % (lo.min(), np.median(lo), lo.max(), (lo < -.03).sum()))
print("\n== 5. Equivalence at other margins (unrounded percentile limits; 1 = whole interval inside)"); MG = (.010, .015, .020, .025, .027, .030, .035); print(" "*34 + " ".join("%.3f" % m for m in MG))
for a, b, f, n in C[:8]: q = OUT[a, b, f, n]["q"]; print(f"{a} - {b} {LAB[f]} {n}".ljust(34), "  ".join("  %d " % (max(abs(q)) < m) for m in MG))
print("\n== 6. Multiplicity, six primary comparisons (post hoc)")
P = [(f, n) for f in FAM for n in NS]; pv = {k: 2*stats.t.sf(abs(OUT["M2", "Full Z", *k]["mean"]/OUT["M2", "Full Z", *k]["se"]), 63) for k in P}; o = sorted(P, key=lambda k: pv[k]); run = 0
for i, k in enumerate(o): run = max(run, min(1, pv[k]*(6-i))); print("difference from zero", k, "p = %.2e" % pv[k], "Holm p = %.2e" % run)
for k in P:
    d = OUT["M2", "Full Z", *k]["d"]; b = np.concatenate([boot(d, 50000, [5, c]) for c in range(20)]); al = .05/6; q = np.quantile(b, [al/2, 1-al/2]); s = OUT["M2", "Full Z", *k]["se"]; t = d.mean()+np.array([-1, 1])*stats.t.ppf(1-al/2, 63)*s
    pe = max(stats.t.sf((d.mean()+.03)/s, 63), stats.t.sf((.03-d.mean())/s, 63)); print("simultaneous 95%% (Bonferroni) %s %d: bootstrap [%+.5f, %+.5f], t [%+.5f, %+.5f] | inside 0.03: %s, %s | TOST p at 0.03 = %.2e" % (*k, *q, *t, max(abs(q)) < .03, max(abs(t)) < .03, pe))
w = OUT["M2 wide", "Full Z", "ISING", 12]; print("wide search, Ising 12: TOST p at 0.03 = %.4f, one-sided 95%% test passes: %s" % (stats.t.sf((w["mean"]+.03)/w["se"], 63), stats.t.sf((w["mean"]+.03)/w["se"], 63) < .05))
print("\n== 7. Unlimited copies, macro-F1")
for m in ("Full Z", "M2"): print(m, " ".join("%s%d %.4f" % (LAB[f], n, np.mean([D[f, n, g]["res"][m]["exact"] for g in range(64)])) for f, n in P))
for f in FAM: d = np.array([D[f, 12, g]["res"]["M2"]["exact"]-D[f, 12, g]["res"]["Full Z"]["exact"] for g in range(64)]); print("  N=12 M2 minus Full Z", LAB[f], "%+.4f [%+.4f, %+.4f]" % (d.mean(), *np.quantile(boot(d), [.025, .975])))
print("\n== 8. Noise"); PS = (0, .005, .01, .02, .05)
for f in FAM:
    for n, c, k in ((12, "zero M2", "direct XOR"), (12, "selected M2", "direct Full Z"), (8, "selected M2", "direct Full Z")):
        G = [g for g in range(64) if c in D[f, n, g]["noise"]]; X = np.array([D[f, n, g]["noise"][c] for g in G]); Y = np.array([D[f, n, g]["noise"][k] for g in G]); print(LAB[f], n, c, "| grids", len(G), (G[0], G[-1]), "| control %.4f" % Y.mean(), "| circuit", np.round(X.mean(0), 4))
        for i, p in enumerate(PS): e = X[:, i]-Y; q = np.quantile(boot(e), [.025, .975]); print("   p=%.3f difference %+.4f [%+.4f, %+.4f] | t interval half-width %.4f" % (p, e.mean(), *q, stats.t.ppf(.975, len(e)-1)*e.std(ddof=1)/len(e)**.5))
        if c == "selected M2": cl = np.array([[D[f, n, g]["noise"]["clean"][m] for m in ("M2", "Full Z")] for g in G]); q = np.quantile(boot(cl[:, 0]-cl[:, 1]), [.025, .975]); print("   clean, same grids, B=16: M2 %.4f, Full Z %.4f, difference %+.4f [%+.4f, %+.4f]" % (*cl.mean(0), (cl[:, 0]-cl[:, 1]).mean(), *q))
print("\n== 9. Selected hyperparameters"); 
for n in NS: print("N", n, "M2 selected at zero angles:", {LAB[f]: sum(np.allclose(D[f, n, g]["res"]["M2"]["p"], 0) for g in range(64)) for f in FAM}, "| wide:", {LAB[f]: sum(np.allclose(D[f, n, g]["res"]["M2 wide"]["p"], 0) for g in range(64)) for f in FAM} if n == 12 else "-")
s = json.load(open(os.path.join(REPO, "study", "summary.json"))); m = 0
for a, b, f, n in C:
    k = f"{a}-{b} {f}{n}" if "wide" not in a else f"{a}-{b} {f}"; m = max(m, *np.abs(np.array(s[k])-[OUT[a, b, f, n]["mean"], *OUT[a, b, f, n]["q"]]))
print("\nlargest difference from the stored summary.json: %.2e" % m)
