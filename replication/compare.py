"""Compare the replication with the published Tables I, II and Fig. 2(d)."""
import json, glob, numpy as np
R = [dict(r, seed=f) for f in sorted(glob.glob("results_seed*.json")) for r in json.load(open(f))]
PAPER = {"M2": (.564,.553,.667,.712), "QR": (.535,.554,.645,.680), "XOR split": (.568,.564,.679,.708), "XOR shared": (.567,.564,.681,.712),
         "XOR physics": (.571,.567,.687,.719), "Full Z": (.572,.567,.687,.724), "XZ": (.558,.545,.689,.716)}
cells = [("XXZ",8),("XXZ",12),("ISING",8),("ISING",12)]; seeds = sorted({r["seed"] for r in R})
get = lambda n, c, s=None: np.array([r["res"][n]["Slow"] for r in R if (r["family"], r["N"]) == c and (s is None or r["seed"] == s)])
print("Slow: paper | mean over all grids (SE) | 8-grid means per run | z of paper vs replication")
Zs = []
for n, v in PAPER.items():
    for c, x in zip(cells, v):
        a = get(n, c); sd = a.std(ddof=1); z = (x-a.mean())/(sd*np.sqrt(1/8+1/len(a))); Zs.append(z)
        print(f"{n:12s}{c[0]:6s}{c[1]:3d}  {x:.3f} | {a.mean():.3f} ({sd/len(a)**.5:.3f}) | "+" ".join(f"{get(n,c,s).mean():.3f}" for s in seeds)+f" | {z:+.2f}")
print("max |z| %.2f, cells with |z|>2: %d of %d" % (np.abs(Zs).max(), (np.abs(Zs) > 2).sum(), len(Zs)))
rng = np.random.default_rng(0)
print("\nPaired contrasts at N=12: paper | all grids, 95% bootstrap CI | per 8-grid run")
for a, b, p in (("M2","Full Z",((-.014,-.027,-.002),(-.011,-.023,.001))), ("XOR shared","XOR split",((0,-.002,.002),(.004,0,.009))), ("XOR physics","XOR shared",((.003,.001,.005),(.007,.005,.009)))):
    for c, q in zip((("XXZ",12),("ISING",12)), p):
        d = get(a,c)-get(b,c); ci = lambda d: np.quantile(d[rng.integers(0,len(d),(10000,len(d)))].mean(1),[.025,.975])
        l, h = ci(d); print(f"{a}-{b} {c[0]}: {q} | {d.mean():+.3f} [{l:+.3f},{h:+.3f}] | "+" ".join("%+.3f[%+.3f,%+.3f]" % ((x:=get(a,c,s)-get(b,c,s)).mean(), *ci(x)) for s in seeds))
print("\nFig. 2(d), 16 copies, N=12; paper XXZ .504/.511/.368, Ising .647/.649/.406 (direct / p=0 / p=.05)")
for f in ("XXZ","ISING"): print(f, {k: round(np.mean([r["res"]["noise"][k] for r in R if r["N"]==12 and r["family"]==f]),3) for k in ("direct","0.0","0.01","0.05")})
print("\nUnlimited-copy macro-F1, N=12; paper Full Z .773/.996, M2 .876/.980")
for n in ("Full Z","M2"): print(n, [round(np.mean([r["res"][n]["exact"] for r in R if r["N"]==12 and r["family"]==f]),3) for f in ("XXZ","ISING")])
