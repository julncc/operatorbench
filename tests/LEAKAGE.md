# Correctness and leakage audit — 24 December 2026

The audit covered Operatorbench's data, models, layers, training, experiment,
inference and visualization modules, plus Datum's records, sources, numerical
solvers, storage, preparation and membership code. Source review was supplemented
by analytic examples, deliberately invalid inputs and actual worker execution.
No downloaded production Well collection was inspected.

Complete regression results, with local IPC enabled:

| Suite | Passed tests | Passed subtests | Skips | Duration |
| --- | ---: | ---: | ---: | ---: |
| Operatorbench | 1,079 | 779 | 6 CUDA-only | 407.05 s |
| Datum | 2,345 | 2,760 | 0 | 119.70 s |

## Confirmed defects repaired

| Defect | Observable consequence | Regression evidence |
| --- | --- | --- |
| LSNO accepted negative velocity/alignment coefficients | A negative velocity penalty rewarded larger velocities; negative alignment failed only during training | LM26–LM29 reject negative coefficients and retain zero |
| Transport pretraining did not validate gradients | A finite forward loss followed by NaN/Inf backward allowed Adam to corrupt weights | PT41 injects bad backward gradients into a real LSNO and verifies every parameter is unchanged |
| Public generation omitted forced Navier–Stokes | Direct numerical generation worked but preparation and experiment loading rejected the same recipe | Datum A01k compares dispatch with direct generation; AE17 prepares and replays real forced-flow trajectories |
| Kelvin–Helmholtz coarse x-Nyquist folding omitted a conjugate contribution | Observations halved that Fourier mode's amplitude when reducing the grid | KH01a–e compare scalar/vorticity fields with independent trigonometric answers, including filtering and the same-grid case |
| Kelvin–Helmholtz first derivatives retained Nyquist symbols | Mixed checkerboard modes generated spurious flow | KH02a–c check absence of spurious flow and exact resolved/Nyquist diffusion without deleting physical squared frequencies |
| Completed single-run resume did not check its checkpoint | Resume reported success after the selected model artifact was deleted | RA01 checks missing last/best checkpoints; WW05 retains successful completed-run reuse |

AE18 still checks rejection of an actually unknown problem. The earlier tests
that called forced Navier–Stokes unavailable were inconsistent with its existing
implementation and have been corrected.

Existing Kelvin–Helmholtz preparations remain authoritative and are not rewritten.
Regenerate them at a new artifact path to obtain corrected numerical values.
Recipe labels remain `v1`; identities are not numerical-content checksums.

## Leakage boundaries checked

- Whole trajectories receive their roles before training windows are indexed.
  Record and scientific-group overlaps are rejected between all role pairs.
- Well directory membership supplies the official roles. Windowing neither
  creates folds nor changes those assignments.
- Maximum-absolute scales use the selected training fields and complete training
  prefix only. Saved scales are bound to the fold, task, channels and training
  membership, and are replayed rather than refitted for validation or test.
- Autoregressive models receive history and optional static conditioning.
  Future reference values do not enter feedback; predictions provide the next
  history. Validation and test retain fixed full forecasts in physical units.
- Transport pretraining uses training windows only. Each fresh model/fold starts with
  its own initialized model and optimizer; checkpoint lookup stays inside the
  declared run and stage. Best-checkpoint selection monitors validation error.
- Lazy trajectory caches belong to individual role datasets and workers. They
  retain tensors rather than HDF5 handles. Source files must remain immutable.
- Exact distributed shards neither pad nor drop observations. An independent
  stress check covered 1,962 sampler configurations; real two-rank tests check
  epoch advancement, coverage, optimizer counts and metric reduction.
- Independent generated-data evaluation rejects the training generation seed
  and checks new groups against the entire prepared population.

These checks found no code-level leakage under the declared identities and
memberships. Passing them does not establish independence that the source
metadata does not describe.

## Remaining scientific limits

Path identities and inode-alias guards cannot detect independently copied
numerical contents, undisclosed cross-file ancestry or same-identity source
mutations. No production-data duplicate or lineage scan was performed.
Layout compatibility checks shape, channel meaning and units; physical grids
and timestamps may differ between trajectories without resampling.

Kelvin–Helmholtz retains full-band initial/diffusive modes and cuts off nonlinear
outputs. This does not make high-frequency products alias-free: on a 16-cell
grid an interaction at mode `(11,3)` can enter retained mode `(-5,3)`. DNS and
time-step convergence still need checking for a chosen experiment. The audit
does not certify accuracy for every supported numerical setting.

Model-default periodic extensions and full-grid objectives do not enforce a
Well dataset's physical boundary conditions. GPU execution and throughput remain
outside the CPU regressions. The test guides record executed commands, results
and skips; this document is not a certificate for external source data.
