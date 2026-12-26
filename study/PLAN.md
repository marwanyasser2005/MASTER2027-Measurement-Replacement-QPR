# Study plan

Written and pushed before the study was run. It replaces the results of Tables I, II and Fig. 2 in the submitted paper, whose original code is not available. The earlier runs in `replication/` (seeds 2027 to 2029) were already seen when this plan was written, so this study uses a new seed.

## Design

- Families: XXZ and transverse-field Ising. Sizes: N = 8, 10, 12.
- 64 independent grids per family and size (384 studies). Base seed 3001. No grid is dropped or rerun.
- Protocol per grid as described in the paper and implemented in `replication/replicate.py`: 32 development states, 64 objective evaluations per architecture, heads fixed before the 32 final states are drawn.

## Main question

M2 minus Full Z in S_low, per family and size.

- 95% percentile bootstrap over grids (10,000 resamples).
- Margin 0.03, unchanged from the submitted paper. Equivalence is claimed only if the whole interval lies inside it.
- The smallest margin that contains each interval is reported as well.

## Secondary questions

1. **Stronger M2 search.** At N = 12, a second search with 256 evaluations (8 starts of 32) instead of 64. Question: is any M2 deficit due to a weak search?
2. **Noise at nonzero angles.** Selected M2 circuits against direct Full Z, 16 copies, frozen clean heads, preparation X faults 0.01, readout flips 0.02, two-qubit Pauli faults after each CNOT with p in {0, 0.005, 0.01, 0.02, 0.05}. Exact single-shot state-vector trajectories. N = 8 on all 64 grids, N = 12 on the first 16 grids because of cost.
3. **Zero-angle noise** as in the submitted Fig. 2(d), N = 12, all 64 grids, same p values.
4. **Ablations.** XOR shared minus XOR split, and XOR physics minus XOR shared.

All outcomes are reported whatever they show. Secondary intervals are descriptive and not corrected for multiplicity.
