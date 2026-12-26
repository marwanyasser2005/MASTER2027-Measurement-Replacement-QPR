# Measurement Replacement Beyond Zero Angles in Quantum Phase Recognition

Code, raw results and audit scripts for the MASTER 2027 paper (Paper ID 7) by Marwan Yasser Hassan Abdelghaffar.

## Contents

| Path | What it is | Paper |
|---|---|---|
| `study/PLAN.md` | Study plan, pushed before the run. Not edited since | Section IV |
| `study/NOTES.md` | Where the run differs from the plan's wording, unplanned analyses, timing evidence, random streams, tolerances | Sections III, IV |
| `study/study.py` | The grid study: 384 studies, 64 grids per family and size | Sections III to V |
| `study/raw/` | Raw result of every study | |
| `study/analyze.py`, `study/results.txt` | All means and intervals. Also draws an earlier version of Fig. 2 | Tables I, II |
| `study/make_tables.py`, `study/figure2.py` | Tables I and II as LaTeX rows, and Fig. 2 as printed | Tables I, II, Fig. 2 |
| `replication/replicate.py` | Benchmark functions used by the study, and the exploratory runs with 24 grids | Section III |
| `analysis/` | Certificate of Proposition 1 on M2, angle scan, continuous searches, noisy test of Eq. (5) | Section II |
| `supplement/` | Complete proofs of Propositions 2 and 3, their exact scope, and how to check them | Section II, Section V |
| `verification/` | Independent checks of the protocol, the statistics, the propositions and the noise model, with their output | all |

## Results in short

- Direct Z readout with five features scores higher than the selected M2 circuit in all six primary comparisons, by 0.009 to 0.025 in S_low.
- All six 95% intervals lie inside the margin of 0.03. The 12-qubit Ising interval nearly reaches it (-0.0293).
- With the wide angle search, the 12-qubit Ising interval is -0.0274 [-0.0321, -0.0229], so equivalence at 0.03 is not established in that secondary comparison.

## Reproduce

Python 3.13 with the versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python replication/test_replicate.py     # circuits, XOR maps and ground states
python study/test_study.py               # noise simulator against exact density matrices
python study/analyze.py                  # statistics from study/raw/. Rewrites summary.json and fig2_results.*
python study/make_tables.py              # rows of Tables I and II
python study/figure2.py                  # Fig. 2, written to study/fig2_camera_ready.*
python verification/proposition_2.py .   # Proposition 2 in exact arithmetic, N = 4 to 16, a few seconds
python verification/proposition_3.py .   # Proposition 3, its assumptions, and the gate-fault threshold
bash verification/run_all.sh 4           # every check, about 6 minutes on four cores
```

The last check repeats 44 randomly chosen studies in a temporary folder and compares them with the stored files. To repeat all 384 studies, move the published results aside first and do not delete them. This takes about 40 minutes on four cores.

```bash
mv study/raw study/raw_published
python study/study.py
diff -r study/raw_published study/raw && echo identical
```

`replication/compare.py` and `replication/sensitivity.py` are run from inside `replication/`.

## Relation to the submitted version

The code behind Tables I, II and Fig. 2 of the version first submitted to the conference was not preserved. This study replaces those results. `replication/comparison.txt` compares the exploratory runs with the submitted numbers.

## Origin and assistance

The M2 and QRNN circuits come from the QNova team repository for AQH 2026 Track 2: https://github.com/marwanyasser2005/AQH-2026-Track2-64-Copy-QML

Anthropic Claude wrote the scripts in this repository under the author's direction.

## License

MIT, see `LICENSE`. The license covers the code, the notes and the raw results in this repository. It does not cover the paper or the QNova team repository.
