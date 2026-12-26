"""Tables, contrasts and Fig. 2 of the paper from raw/. Usage: python analyze.py [raw_dir]"""
import glob, json, os, sys
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "raw")
R = sorted((json.load(open(f)) for f in glob.glob(os.path.join(RAW, "*.json"))), key=lambda r: (r["family"], r["N"], r["grid"]))
FAM, NS, PS, BS = ("XXZ", "ISING"), (8, 10, 12), (0, .5, 1, 2, 5), (4, 8, 16, 32, 64); LAB = {"XXZ": "XXZ", "ISING": "Ising"}
sel = lambda f, N: [r for r in R if r["family"] == f and r["N"] == N]
S = lambda m, f, N: np.array([r["res"][m]["Slow"] for r in sel(f, N)])
def ci(d, seed=0):
    d = np.asarray(d); b = d[np.random.default_rng(seed).integers(0, len(d), (10000, len(d)))].mean(1); return float(d.mean()), *map(float, np.quantile(b, [.025, .975]))
fmt = lambda t, k=3: "%+.*f [%+.*f, %+.*f]" % (k, t[0], k, t[1], k, t[2])
out = {"grids": {f"{f}{N}": len(sel(f, N)) for f in FAM for N in NS}}; print(out["grids"])
print("\nTable I: mean S_low (standard error)")
for m in ("M2", "QR", "XOR split", "XOR shared", "XOR physics", "Full Z", "XZ"):
    v = [S(m, f, N) for f in FAM for N in NS]; out[m] = [float(x.mean()) for x in v]; print(m.ljust(12), "  ".join("%.3f (%.3f)" % (x.mean(), x.std(ddof=1)/len(x)**.5) for x in v))
print("\nPaired contrasts, 95% bootstrap interval, smallest margin")
for a, b in (("M2", "Full Z"), ("XOR shared", "XOR split"), ("XOR physics", "XOR shared"), ("M2", "XOR split"), ("QR", "Full Z")):
    for f in FAM:
        for N in NS:
            t = ci(S(a, f, N) - S(b, f, N)); out[f"{a}-{b} {f}{N}"] = t; print(f"{a} minus {b}".ljust(30), LAB[f].ljust(6), N, fmt(t, 4), "margin %.4f" % max(abs(t[1]), abs(t[2])), "| inside 0.03:", max(abs(t[1]), abs(t[2])) < .03)
print("\nStronger search, N=12")
for f in FAM:
    for a, b in (("M2 wide", "Full Z"), ("M2 wide", "M2")): t = ci(S(a, f, 12) - S(b, f, 12)); out[f"{a}-{b} {f}"] = t; print(a, "minus", b, LAB[f], fmt(t, 4))
print("\nUnlimited copies, macro-F1")
for m in ("Full Z", "M2"): out["exact "+m] = [float(np.mean([r["res"][m]["exact"] for r in sel(f, N)])) for f in FAM for N in NS]; print(m, np.round(out["exact "+m], 3))
print("\nNoise, 16 copies, circuit minus direct control under the same faults"); D = {}
for f in FAM:
    for N, c, k in ((12, "zero M2", "direct XOR"), (12, "selected M2", "direct Full Z"), (8, "selected M2", "direct Full Z")):
        q = [r["noise"] for r in sel(f, N) if c in r["noise"]]; A = np.array([x[c] for x in q]); B = np.array([x[k] for x in q])
        D[f, N, c] = [ci(A[:, i] - B) for i in range(5)]; out[f"noise {f}{N} {c}"] = dict(n=len(q), circuit=A.mean(0).tolist(), control=float(B.mean()), diff=D[f, N, c])
        print(LAB[f], N, c.ljust(12), "grids", len(q), "| control %.3f | circuit" % B.mean(), np.round(A.mean(0), 3), "| diff p=0", fmt(D[f, N, c][0]), "| p=5%", fmt(D[f, N, c][4]))
        if c == "selected M2": print("      clean: M2 %.3f, Full Z %.3f" % tuple(np.mean([[x["clean"][m] for m in ("M2", "Full Z")] for x in q], 0)))
json.dump(out, open(os.path.join(H, "summary.json"), "w"), indent=1)

# ---- Fig. 2 at final print size
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444", "text.color": "#191919", "axes.labelcolor": "#191919", "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 4, figsize=(7.16, 1.92), gridspec_kw=dict(wspace=.56, left=.06, right=.995, bottom=.2, top=.9))
M = (("Full Z", "Full Z", "#f47230", "s"), ("XOR physics", "XOR physics", "#00b894", "D"), ("M2", "M2", "#257de0", "o"), ("QR", "QRNN", "#6a4ce2", "^"))
for a, f, t in zip(ax[:2], FAM, "ab"):
    for j, (m, l, c, k) in enumerate(M):
        F = np.array([r["res"][m]["F"] for r in sel(f, 12)]); a.errorbar(np.arange(5) + (j-1.5)*.07, F.mean(0), 1.96*F.std(0, ddof=1)/len(F)**.5, color=c, marker=k, ms=3.6, lw=1.2, elinewidth=.8, mec="white", mew=.4, label=l)
    a.set_xticks(range(5), BS); a.set_xlabel("Copies per state, $B$"); a.set_title(f"({t}) {LAB[f]}, $N=12$"); a.grid(axis="y", lw=.4, color="#e3e3e3"); a.set_axisbelow(True)
ax[0].set_ylabel("Macro-F1", labelpad=1); ax[0].legend(frameon=False, loc="upper left", handlelength=1.6, labelspacing=.25, borderaxespad=.1)
G = {"XXZ": ("#1757ac", "o"), "ISING": ("#ec4647", "s")}; a = ax[2]; a.axhspan(-.03, .03, color="#efefef", lw=0); a.axhline(0, color="#999999", lw=.6)
for j, f in enumerate(FAM):
    t = np.array([out[f"M2-Full Z {f}{N}"] for N in NS]); a.errorbar(np.arange(3)+(j-.5)*.18, t[:, 0], [t[:, 0]-t[:, 1], t[:, 2]-t[:, 0]], color=G[f][0], marker=G[f][1], ms=4.2, lw=0, elinewidth=1.2, mec="white", mew=.4, label=LAB[f])
a.set_xticks(range(3), NS); a.set_xlim(-.5, 2.5); a.set_xlabel("Qubits, $N$"); a.set_ylabel(r"M2 $-$ Full Z, $S_{\mathrm{low}}$", labelpad=2); a.set_title(r"(c) Paired difference"); a.set_ylim(-.052, .042); a.set_yticks([-.04, -.02, 0, .02, .04]); a.text(1, .0265, r"margin $\pm0.03$", ha="center", va="top", fontsize=7, color="#666666"); a.legend(frameon=False, loc="lower center", ncol=2, handlelength=.8, columnspacing=1.6, handletextpad=.5, borderaxespad=.1)
a = ax[3]; a.axhline(0, color="#999999", lw=.6)
for f in FAM:
    for c, ls, face in (("zero M2", "-", G[f][0]), ("selected M2", "--", "white")):
        t = np.array(D[f, 12, c]); a.errorbar(PS, t[:, 0], [t[:, 0]-t[:, 1], t[:, 2]-t[:, 0]], color=G[f][0], ls=ls, marker=G[f][1], ms=3.6, mfc=face, mew=.8, mec=G[f][0], lw=1.2, elinewidth=.8, label=f"{LAB[f]}, {'zero angles' if c == 'zero M2' else 'selected'}")
a.set_xlabel("CNOT fault probability (%)"); a.set_ylabel("Circuit $-$ control, macro-F1", labelpad=1); a.set_title("(d) Shared noise, $N=12$"); a.set_ylim(-.47, .03); a.legend(frameon=False, loc="lower left", handlelength=2.2, labelspacing=.25, borderaxespad=.1)
for e in ("pdf", "png"): fig.savefig(os.path.join(H, "fig2_results."+e), dpi=300)
