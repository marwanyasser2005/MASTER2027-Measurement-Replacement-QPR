"""LaTeX rows of Tables I and II of the camera-ready paper, from raw/. Usage: python make_tables.py [main.tex]
With a file name, the rows also replace the text between the %BEGIN and %END markers of that file."""
import json, os, re, sys, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", ""); FAM = ("XXZ", "ISING"); NS = (8, 10, 12); D = {(f, n, g): json.load(open(R+f"{f}_{n}_{g:02d}.json"))["res"] for f in FAM for n in NS for g in range(64)}
S = lambda m, f, n: np.array([D[f, n, g][m]["Slow"] for g in range(64)]); C = [(f, n) for f in FAM for n in NS]
pz = lambda x: abs(np.sin(x)) < 1e-9; hf = lambda x: abs(np.cos(x)) < 1e-9
ok = lambda p: all(pz(p[i]) for i in (0, 1, 3, 4)) or (hf(p[1]) and hf(p[3]) and all(pz(p[i]) for i in (0, 2, 4)))      # Proposition 2
rows = [("M2", "M2", "12", "$N$"), ("QR", "QRNN", "12", "$2(N-1)$"), ("XOR split", "XOR split", "12", "0"), ("XOR shared", "XOR shared", "12", "0"), ("XOR physics", "XOR physics", "14", "0"), ("Full Z", "Full Z", "5", "0"), ("XZ", "X/Z", "10", "0")]
one = "".join(f"{l} & {a} & {c} & "+" & ".join("%.3f" % S(k, f, n).mean() for f, n in C)+"\\\\ \\hline\n" for k, l, a, c in rows)
one += "\\multicolumn{3}{|l|}{Grids (of 64) where selected M2 passes Prop.~\\ref{prop:pass}} & "+" & ".join(str(sum(ok(D[f, n, g]["M2"]["p"]) for g in range(64))) for f, n in C)+"\\\\ \\hline\n"
def ci(d): b = d[np.random.default_rng(0).integers(0, 64, (10000, 64))].mean(1); return 1e3*np.array([d.mean(), *np.quantile(b, [.025, .975])])
fm = lambda x: "$%+.*f$" % (2 if abs(round(x, 1)) == 0 else 1, x)      # two decimals if one would print a signed zero
iv = lambda q: f"{fm(q[0])} [{fm(q[1])}, {fm(q[2])}]"
L = [("M2", "Full Z", n, f"M2 $-$ Full Z, $N={n}$") for n in NS]+[("M2 wide", "Full Z", 12, "Wide M2 $-$ Full Z"), ("M2", "XOR split", 12, "M2 $-$ split XOR"), ("XOR shared", "XOR split", 12, "Shared $-$ split XOR"), ("XOR physics", "XOR shared", 12, "Physics $-$ shared XOR")]
two = "".join(f"{l} & "+" & ".join(iv(ci(S(a, f, n)-S(b, f, n))) for f in FAM)+"\\\\ \\hline\n" for a, b, n, l in L)
print(one+two)
if len(sys.argv) > 1:
    t = open(sys.argv[1]).read()
    for k, v in (("SCORES", one), ("PAIRED", two)): t, c = re.subn(f"%BEGIN {k}\n.*?%END {k}\n", lambda m: f"%BEGIN {k}\n{v}%END {k}\n", t, flags=re.S); assert c == 1
    open(sys.argv[1], "w").write(t)
