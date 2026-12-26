"""Exploratory runs (replication/, seeds 2027, 2028, 2029, 8 grids each): recomputes the 24-grid M2 minus Full Z intervals and
checks whether the random streams of different run seeds overlap. Usage: python exploratory_run.py REPO"""
import json, sys, numpy as np
R = sys.argv[1]+"/replication/"; A = {s: json.load(open(R+f"results_seed{s}.json")) for s in (2027, 2028, 2029)}
def ci(d): b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); return "%+.5f [%+.5f, %+.5f]" % (d.mean(), *np.quantile(b, [.025, .975]))
for f in ("XXZ", "ISING"):
    for n in (8, 12):
        d = np.array([r["res"]["M2"]["Slow"]-r["res"]["Full Z"]["Slow"] for s in A for r in A[s] if r["family"] == f and r["N"] == n]); print(f"M2 - Full Z {f:5s} N={n:2d} grids={len(d)}  {ci(d)}")
print("\nRandom streams. replicate.py draws development parameters from default_rng([s, N, grid, fam]) and final distances from default_rng([s+1, N, grid, fam]).")
for s in (2027, 2028):
    w = []
    for f in (0, 1):
        for n in (8, 12):
            for g in range(8):
                final = np.random.default_rng([s+1, n, g, bool(f)]); u = (final.uniform(np.log(.015), np.log(.25), 32)-np.log(.015))/(np.log(.25)-np.log(.015))
                dev = np.random.default_rng([s+1, n, g, bool(f)]); v = np.concatenate([(dev.uniform(.35, .70, 16)-.35)/.35, (dev.uniform(1.30, 1.65, 16)-1.30)/.35]); w.append(abs(u-v).max())
    print(f"final uniforms of run {s} versus development uniforms of run {s+1}: largest difference over 32 grids {max(w):.1e} -> {'IDENTICAL' if max(w) < 1e-12 else 'different'}")
print("\nMain study (study.py) uses [3001, ...] for development and [3002, ...] for the final test, and no run with seed 3002 or 3000 exists, so no overlap occurs there.")
k = set()
for n in (8, 10, 12):
    for g in range(64):
        for f in (0, 1):
            for a in ([3001, n, g, f], [3001, n, g, f, 7], [3002, n, g, f]): k.add(np.random.default_rng(a).random(4).tobytes())
print("distinct main-study generators:", len(k), "of", 3*64*2*3)
