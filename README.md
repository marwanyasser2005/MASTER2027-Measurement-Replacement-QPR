# Measurement Replacement Beyond Zero Angles in Quantum Phase Recognition

Code accompanying the MASTER 2027 paper (Paper ID 7) by Marwan Yasser Hassan Abdelghaffar.

## Contents

| Path | What it does | Paper |
|---|---|---|
| `study/PLAN.md` | Study plan, pushed before the run | Section IV |
| `study/study.py` | The grid study: 384 studies, 64 grids per family and size | Sections III to V |
| `study/raw/` | Raw result of every study | |
| `study/analyze.py`, `study/results.txt` | Tables I and II, Fig. 2 and all intervals | Tables I, II, Fig. 2 |
| `study/test_study.py` | Noise simulator against exact density matrices | |
| `replication/replicate.py` | Benchmark functions used by the study, and the earlier 24-grid run | Section IV |
| `analysis/m2_audit.py` | Certificate of Proposition 1 on M2, and the noisy test of Eq. (5) | Section II |
| `analysis/m2_scan.py`, `m2_optimize.py`, `m2_noise.py` | Angle grid scan, continuous searches, readout noise at nonzero angles | Section II |

## Relation to the submitted version

The code behind Tables I, II and Fig. 2 of the version first submitted to the conference was not preserved. The study here replaces those results. `replication/comparison.txt` compares the earlier 24-grid run with the submitted numbers.

`analyze.py` was pushed shortly after the run started and before any result was read. Later edits to it changed only the layout of the figure.

## Run

```bash
pip install -r requirements.txt
cd study && python test_study.py
python analyze.py          # tables and figure from the stored results
rm -r raw && python study.py   # full run, about 40 minutes on four cores
```

## Origin and assistance

The M2 and QRNN circuits come from the QNova team repository for AQH 2026 Track 2: https://github.com/marwanyasser2005/AQH-2026-Track2-64-Copy-QML

Anthropic Claude wrote the scripts in this repository under the author's direction.
