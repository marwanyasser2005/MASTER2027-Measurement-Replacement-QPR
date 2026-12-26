"""Counts every simulated copy of whole studies from the instrumented run and compares it with the accounting. Usage: python total_copies.py REPO"""
import sys; sys.argv = [sys.argv[0], sys.argv[1]]; sys.path.insert(0, __file__.rsplit("/", 1)[0]); import audit_protocol as A
from multiprocessing import Pool
sel = 2*98304+4*1536+4608; fin = 7*(61440+122880)
def one(a):
    L = A.run(*a); return a, sum(e[2] for e in L if e[0] == "copies")
if __name__ == "__main__":
    J = [("XXZ", 8, 1), ("XXZ", 10, 1), ("ISING", 12, 20), ("ISING", 12, 3)]
    with Pool(4) as p: R = p.map(one, J)
    ex = {("XXZ", 8, 1): sel+fin+6*6144, ("XXZ", 10, 1): sel+fin, ("ISING", 12, 20): sel+fin+393216+61440+122880+6*6144, ("ISING", 12, 3): sel+fin+393216+61440+122880+12*6144}
    print("\n== all copies per study"); [print(a, "counted", n, "| expected", ex[a], "| equal", n == ex[a]) for a, n in R]
    a, b = sel+fin, sel+fin+393216+61440+122880; print("scores: per grid", a, "at N=8,10 and", b, "at N=12 | all 384 studies", 256*a+128*b, "| noise study", 128*6*6144+128*6*6144+32*6*6144, "| total", 256*a+128*b+288*6*6144)
