# Measurement Replacement Beyond Zero Angles in Quantum Phase Recognition

Code accompanying the MASTER 2027 paper (Paper ID 7) by Marwan Yasser Hassan Abdelghaffar.

## Contents

| Path | What it does | Paper |
|---|---|---|
| `analysis/m2_audit.py` | Certificate of Proposition 1 on the M2 circuit, and the noisy test of Eq. (5) | Sections II-B to II-D |
| `analysis/m2_scan.py` | Angle grid scan and random settings | Section II-B |
| `analysis/m2_optimize.py` | 1,200 continuous searches for exact passes | Section II-B |
| `analysis/m2_noise.py` | Readout-noise test at nonzero angles | Section II-D |
| `replication/replicate.py` | Independent re-implementation of the grid benchmark | Section IV |
| `replication/compare.py` | Comparison with Tables I, II and Fig. 2(d) | Section IV |
| `replication/sensitivity.py` | Effect of different readings of the training protocol | not in the paper |
| `replication/results_seed*.json` | Raw results of the three repetitions | Section IV |

## What this is not

`replication/` is **not** the original code that produced Tables I, II and Fig. 2 of the paper. It was written from the description in the paper, with new seeds.

The replication agrees with most cells of Table I. It does not reproduce the level of XXZ at N = 8 (about 0.02 to 0.03 lower), and it does not support equivalence of M2 and Full Z at 0.03 on Ising. See `replication/comparison.txt`.

## Run

```bash
pip install -r requirements.txt
cd analysis && python m2_audit.py && python m2_scan.py && python m2_optimize.py && python m2_noise.py
cd ../replication && python test_replicate.py
for s in 2027 2028 2029; do python replicate.py 8 $s; done
python compare.py
```

Each repetition took under two minutes on four cores.

## Origin and assistance

The M2 and QRNN circuits come from the QNova team repository for AQH 2026 Track 2: https://github.com/marwanyasser2005/AQH-2026-Track2-64-Copy-QML

Anthropic Claude wrote the scripts in this repository under the author's direction.
