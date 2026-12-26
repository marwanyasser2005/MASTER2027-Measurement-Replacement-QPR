# Notes on the study

Written on 26 December 2026, after the results were known. `PLAN.md`, `study.py`, `analyze.py`, `replication/replicate.py` and `raw/` are unchanged. Where the wording of the plan or of a code comment differs from what the code does, this file says so.

## 1. Where the run differs from the wording

| Topic | Wording | What the code does |
|---|---|---|
| Final test | `PLAN.md`: "heads fixed before the 32 final states are drawn". Comment in `replicate.py`: "final states only after heads are fixed" | Angles, the X/Z allocation and `C` are selected first. A separate random stream then generates the 32 final states. The final heads are fitted after that, on new measurements of the 24 development states. |
| Eight interpolation states | The protocol reserves 8 of the 32 development states for interpolation | They are generated and solved, but never measured or scored (`idx[:, 12:]` is not used). |
| Reporting copies | An earlier draft of the paper gave 24,576 copies | 24,576 is the number per training-shot run. The final states are measured again in each of the five runs, which gives 122,880 per method and grid. Within a run, the five heads (one per budget) share the same copies. |

No final state, final measurement or final label enters selection, standardization or fitting. `verification/audit_protocol.py` records the order of every call and every copy.

## 2. Analyses that the plan does not contain

- In `analyze.py`: M2 minus XOR split, QRNN minus Full Z, and the unlimited-copy scores.
- Post hoc, after the results were known: the classification of the selected circuits by Proposition 2, the split of the noise results into passing and nonpassing circuits, equivalence at margins other than 0.03, and the multiplicity checks.

The six M2 minus Full Z differences remain the only primary comparisons.

## 3. Evidence about timing

GitHub's server log of pushes to `main` (26 December 2026, UTC):

| Time | Content |
|---|---|
| 14:56:03 | `PLAN.md` and `study.py` |
| 14:56:55 | `analyze.py` |
| 14:57:19 | first 4 of the 384 result files |
| 15:36:44 | all result files, tables and figure |
| 15:53:04 | spacing in the figure |

- The plan and the margin were therefore public before any result of this study was committed. This is not a formal preregistration.
- The commit message of `analyze.py` says that it was written before the results were read. The history cannot show this, because the run had already started.
- Later edits to `analyze.py` changed only the layout of the figure (`git diff 2788415 764452f -- study/analyze.py`).
- The exploratory runs in `replication/` had been seen before the plan was written.

## 4. Random streams

- This study: `[3001, N, grid, family]` for development, the same with a fifth entry 7 for the wide search, and `[3002, N, grid, family]` for the final test. All 1,152 streams are distinct.
- Exploratory runs with seeds 2027, 2028 and 2029: `replicate.py` uses seed `s` for development and `s+1` for the final test. The final distances of one run and the development parameters of the next run therefore come from the same random numbers. This leaks nothing within a grid, but the 24 exploratory grids are not fully independent.
- `scipy.sparse.linalg.eigsh` creates an unseeded generator. It has no effect here, because a start vector is given. Repeated studies are byte-identical.

## 5. Tolerances and what they prove

- `analysis/m2_scan.py` calls a setting an exact pass if every off-diagonal entry is below 1e-9. `analysis/m2_optimize.py` uses 1e-6, and 1e-4 to call a unitary monomial. A numerical search cannot prove that no other pass exists.
- Proposition 2 rests on a proof. `verification/verify_exact_passes.py` lists the symbolic Pauli coefficients it uses, and `verification/verify_grid_exact.py` checks the grid of multiples of pi/4 at N = 4 in exact arithmetic, without a tolerance.
- The random-angle values in `analysis/m2_scan.py` are the half-sum of Eq. (3) before it is clipped at one. The median, 4.2, is stable. The minimum depends on the sample (0.49 to 1.28 in ten new samples of 4,000), so the paper does not quote it.

## 6. Scope of Proposition 3 and the 32 noisy circuits at N = 12

- Proposition 3 assumes ideal gates and equal readout flip rates in circuit and reference. With gate faults, exact replacement of zero-angle M2 becomes possible again from a numerical threshold near 6.85% up to p = 15/16 (r = 0.02, N = 4 to 12), because faults weaken the circuit and not the reference. The value 6.85% is rounded. At N = 12 the threshold is 6.8514%, and at exactly p = 0.0685 the smallest entry of K is still about -6.7e-10. All fault rates of the study are below the threshold. `supplement/supplement.pdf`, Section 5, gives the argument.
- Of the 384 selected M2 circuits, 243 pass Proposition 2: 127 have zero angles, and 116 differ from them only in theta3. None belongs to family (b), which exists by Proposition 2 but was never selected.
- Of the 32 selected circuits with a noisy simulation at N = 12, 14 have zero angles, 9 differ from them only in theta3, and 9 do not pass Proposition 2. That theta3 does not change noisy outcomes follows from the noise model (supplement, Section 6), not from equality of the ideal laws.

## 7. Environment

Python 3.13.18 on x86-64 Linux with the versions in `requirements.txt`. `replicate.py` sets the linear-algebra libraries to one thread. Repeats were byte-identical in this environment. Another processor or library build can change the last digits of a ground state, and through them single sampled outcomes.
