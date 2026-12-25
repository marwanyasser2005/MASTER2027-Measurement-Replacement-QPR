"""Do plausible readings of the protocol explain the gaps? Fixed features only (Full Z, split XOR), 24 grids per cell."""
from replicate import *
V = ("per-budget head", "one head, budgets pooled", "one head, 64 copies", "train on 16 states", "test grid as development")
def cell(a):
    fam, N, g = a; rng = np.random.default_rng([99, N, g, fam == "XXZ"]); y = np.repeat([0, 1], 16)
    dev = np.concatenate([rng.uniform(.35, .70, 16), rng.uniform(1.30, 1.65, 16)]); d = np.exp(rng.uniform(np.log(.015), np.log(.25), 32))
    S = np.stack([ground(fam, N, x) for x in dev]); Sf = np.stack([ground(fam, N, x) for x in np.where(y == 0, 1-d, 1+d)])
    o = np.concatenate([rng.permutation(16)[:12], 16+rng.permutation(16)[:12]]); s16 = np.concatenate([o[:8], o[12:20]]); r = {}
    for n in ("Full Z", "XOR split"):
        m = Method(n, N); Pf, Ps = m.prep(Sf), m.prep(S); F = {v: [] for v in V}
        for run in range(5):
            X = m.sample(Pf, 12, BS, rng); T = m.sample([p[o] for p in Ps], 8, BS, rng); A = m.sample(Ps, 12, BS, rng)
            pb = [Head(*flat(T[:, :, i], y[o]), 1.) for i in range(3)]; q = Head(*flat(T.reshape(len(o), -1, T.shape[-1]), y[o]), 1.); h = Head(*flat(T[:, :, 4], y[o]), 1.)
            k = np.concatenate([np.arange(8), np.arange(12, 20)]); t = [Head(*flat(T[k][:, :, i], y[o][k]), 1.) for i in range(3)]
            w = lambda f, X: sum(c * score(f(i), X[:, :, i], y) for i, c in enumerate((.4, .35, .25)))
            for v, x in zip(V, (w(lambda i: pb[i], X), w(lambda i: q, X), w(lambda i: h, X), w(lambda i: t[i], X), w(lambda i: pb[i], A))): F[v].append(x)
        r[n] = {v: float(np.mean(x)) for v, x in F.items()}
    return (fam, N), r
if __name__ == "__main__":
    C = [("XXZ", 8), ("XXZ", 12), ("ISING", 8), ("ISING", 12)]
    with Pool(4) as p: R = p.map(cell, [(*c, g) for c in C[::-1] for g in range(24)], chunksize=1)
    print("%-26s" % "cells", C)
    for n, ref in (("Full Z", (.572, .567, .687, .724)), ("XOR split", (.568, .564, .679, .708))):
        print(n, "paper".ljust(20), ref)
        for v in V: print("  %-26s" % v, [round(np.mean([r[n][v] for c, r in R if c == k]), 3) for k in C])
    sd = [np.std([r["Full Z"][V[0]] for c, r in R if c == k], ddof=1) for k in C]; print("grid SD, Full Z", np.round(sd, 4), "SE for 8 grids", np.round(np.array(sd)/8**.5, 4))
