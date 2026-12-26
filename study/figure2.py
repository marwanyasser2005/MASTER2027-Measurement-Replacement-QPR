"""Fig. 2 of the camera-ready paper, from raw/. Intervals use the same bootstrap as analyze.py (percentile, 10,000 resamples, seed 0).
Panel (c) adds the secondary wide search. Panel (d) shows the two noise studies that cover all 64 grids. Usage: python figure2.py"""
import json, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); FAM = ("XXZ", "ISING"); NS = (8, 10, 12); LAB = {"XXZ": "XXZ", "ISING": "Ising"}; PS = (0, .5, 1, 2, 5)
D = {(f, n, g): json.load(open(os.path.join(H, "raw", f"{f}_{n}_{g:02d}.json"))) for f in FAM for n in NS for g in range(64)}
S = lambda m, f, n: np.array([D[f, n, g]["res"][m]["Slow"] for g in range(64)])
def ci(d): b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return d.mean(), *np.quantile(b, [.025, .975])
bar = lambda t: [t[:, 0]-t[:, 1], t[:, 2]-t[:, 0]]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666", "xtick.color": "#333333", "ytick.color": "#333333", "text.color": "#191919", "axes.labelcolor": "#191919", "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})
fig = plt.figure(figsize=(7.16, 2.04)); ax = [fig.add_axes([x, .185, w, .715]) for x, w in ((.064, .178), (.296, .178), (.551, .186), (.813, .183))]
M = (("Full Z", "Full Z", "#f47230", "s", "-"), ("XOR physics", "XOR physics", "#00b894", "D", "--"), ("M2", "M2", "#257de0", "o", "-"), ("QR", "QRNN", "#6a4ce2", "^", "-"))
for a, f, t in zip(ax[:2], FAM, "ab"):
    for j, (m, l, c, k, ls) in enumerate(M):
        F = np.array([D[f, 12, g]["res"][m]["F"] for g in range(64)]); a.errorbar(np.arange(5)+(j-1.5)*.08, F.mean(0), 1.96*F.std(0, ddof=1)/8, color=c, marker=k, ms=3.8, lw=1.2, ls=ls, elinewidth=.8, mec="white", mew=.4, label=l)
    a.set_xticks(range(5), (4, 8, 16, 32, 64)); a.set_xlabel("Copies per state, $B$", labelpad=2); a.set_title(f"({t}) {LAB[f]}, $N=12$", pad=5); a.grid(axis="y", lw=.4, color="#e3e3e3"); a.set_axisbelow(True)
ax[0].set_ylabel("Macro-F1", labelpad=2); ax[0].legend(frameon=False, loc="upper left", handlelength=1.8, labelspacing=.2, borderaxespad=0, handletextpad=.5)
G = {"XXZ": ("#1757ac", "o"), "ISING": ("#ec4647", "s")}; a = ax[2]; a.axhspan(-.03, .03, color="#eeeeee", lw=0); a.axhline(0, color="#999999", lw=.6)
for j, f in enumerate(FAM):
    c, k = G[f]; t = np.array([ci(S("M2", f, n)-S("Full Z", f, n)) for n in NS]); a.errorbar(np.arange(3)+(-.25, .09)[j], t[:, 0], bar(t), color=c, marker=k, ms=4.4, lw=0, elinewidth=1.2, mec="white", mew=.4, label=LAB[f])
    t = np.array([ci(S("M2 wide", f, 12)-S("Full Z", f, 12))]); a.errorbar([2+(-.09, .25)[j]], t[:, 0], bar(t), color=c, marker=k, ms=3.8, lw=0, elinewidth=1.2, mec=c, mew=.9, mfc="white", label=f"{LAB[f]}, wide search")
a.set_xticks(range(3), NS); a.set_xlim(-.5, 2.5); a.set_ylim(-.037, .045); a.set_yticks([-.03, -.02, -.01, 0, .01, .02, .03]); a.set_xlabel("Qubits, $N$", labelpad=2); a.set_ylabel(r"M2 $-$ Full Z, $S_{\mathrm{low}}$", labelpad=2); a.set_title("(c) Paired difference", pad=5)
h, l = a.get_legend_handles_labels(); o = [0, 2, 1, 3]; a.legend([h[i] for i in o], [l[i] for i in o], frameon=False, loc="upper left", ncol=1, handlelength=.8, labelspacing=.12, handletextpad=.5, borderaxespad=.1)
a = ax[3]; a.axhline(0, color="#999999", lw=.6)
for f in FAM:
    for n, m, k0, ls, face, l in ((12, "zero M2", "direct XOR", "-", None, "zero angles"), (8, "selected M2", "direct Full Z", "--", "white", "selected")):
        c, k = G[f]; A = np.array([D[f, n, g]["noise"][m] for g in range(64)]); B = np.array([D[f, n, g]["noise"][k0] for g in range(64)]); t = np.array([ci(A[:, i]-B) for i in range(5)])
        a.errorbar(PS, t[:, 0], bar(t), color=c, ls=ls, marker=k, ms=3.8, mfc=face or c, mec=c, mew=.8, lw=1.2, elinewidth=.8, label=f"{LAB[f]}, {l}")
a.set_xticks(range(6)); a.set_xlabel("CNOT fault probability (%)", labelpad=2); a.set_ylabel("Circuit $-$ control, macro-F1", labelpad=2); a.set_title("(d) Shared noise, $B=16$", pad=5); a.set_ylim(-.47, .055); a.set_yticks([-.4, -.3, -.2, -.1, 0]); a.legend(frameon=False, loc="lower left", handlelength=2., labelspacing=.12, borderaxespad=0, handletextpad=.5)
for e in ("pdf", "png"): fig.savefig(os.path.join(H, "fig2_camera_ready."+e), dpi=300, metadata={"CreationDate": None} if e == "pdf" else None)
