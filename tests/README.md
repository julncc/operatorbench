# Tests

Run from the workspace root, with PyTorch, NumPy, neuraloperator 2.0.0,
Lightning 2.6, Matplotlib and pytest installed:

```sh
PYTHONPATH=operatorbench/src:datum/src MPLBACKEND=Agg python -m pytest -q operatorbench/tests
```

Relative-error, shared-spectrum and shearlet comparisons also use the local
`lsno-bench-github/lsno-bench` checkout. The [catalog](CASES.md) describes each
test and why it matters. The two-worker training checks also need local
networking; they are skipped if it is unavailable.

## All-problem runner check — 10 December 2026

The focused configuration, comparison and runner checks passed on CPU. They
include two real small problem runs with saved comparison images, a scheduling
check covering all 15 configured problems, and checks of campaign resume and
source revisions. Scheduling all 15 problems is tested without training all
225 models. Real eight-GPU execution and SLURM job arrays were not tested.

## All-experiments configuration check — 10 December 2026

The focused run passed 13 tests and 83 subtests. It covers all 15 cases, the
shared root, five selected folds, generated field shapes, model construction
and prediction at each data shape, split sizes and execution settings. A short
two-channel wave experiment trains all three models and saves both channel
comparisons on CPU. One full 50-frame trajectory was also generated for each
case. The full 1,280-trajectory datasets, numerical convergence and eight-GPU
execution were not tested.

The updated five-fold configuration was checked separately: each fold has 768
training, 256 validation and 256 test trajectory groups with no overlap.

Configuration checks passed for 60 tests and 18 subtests, with two additional
checks of invalid roots and case symlinks. They cover root path resolution,
ambiguous paths and reloading saved worker settings.

## Comparison runner check — 10 December 2026

The configuration, image, experiment-file and initial comparison tests passed
114 tests and 39 subtests on CPU. The comparison tests train LSNO, SNO and FNO
on a small saved split, then check image files, best-checkpoint selection, data
separation, fold ordering and resume. The updated shared-root comparison run
passed 14 tests and 12 subtests. Its five-fold scheduling check records calls
instead of training all 15 models; the actual three-model run uses one fold.
These checks do not verify real eight-GPU or SLURM execution.

## Comparison configuration check — 10 December 2026

The comparison and single-experiment configuration tests passed 55 tests and
18 subtests. They check the default and custom model order, folds, image count,
model overrides and invalid settings. Configuration loading does not generate
data or construct models. The comparison runner uses these settings.

## Rollout plot check — 10 December 2026

The focused plot tests passed 15 tests and 12 subtests. They check the displayed
fields, forecast and frame labels, shared color scales, signed errors, invalid
inputs and PNG saving. The comparison runner saves the resulting images.

## Runner check — 10 December 2026

The focused runner suite passed 30 tests and two subtests on CPU. It checks
case selection, model runs, pretraining, checkpoints, resume, locks and
two-process Lightning training with simulated SLURM allocation variables.
A separate single-device run with a nonzero SLURM task rank also passed.
Actual SLURM job arrays and eight-GPU execution have not been tested here.

The full package suite passed **464 tests and 351 subtests**, with six CUDA
tests skipped, before the final device-count and per-stage checks were added.

## Experiment file check — 10 December 2026

The focused run passed 34 tests on CPU. It checks saved settings and
provenance, real Datum preparation files, status and pretraining records,
resume checks, concurrent creation, failed file publication and overwrite
protection. These checks do not verify array contents or checkpoint
compatibility; those remain the responsibility of the data and training APIs.
The full package suite passed **446 tests and 349 subtests**. Six CUDA tests
were skipped because no GPU was available.

## Experiment configuration check — 10 December 2026

The focused run passed 35 tests and 14 subtests. It checks path resolution,
model and training defaults, case and fold selection, history compatibility,
invalid settings and JSON serialization. Small integration tests pass the
resolved sections to the existing Datum and model loaders; loading the unified
configuration itself does not generate data. It also checks the example's
eight GPU, 52 generation worker and four loading worker settings. The full
package suite passed
**412 tests and 349 subtests**. Six CUDA tests were skipped because no GPU was
available. Eight-GPU execution has not yet been tested.

## Transport pretraining check — 9 December 2026

The focused run passed 36 tests and 44 subtests on CPU. It checks all
training windows, saved Datum roles, disjoint distributed shards, the
one-step objective and optimizer, a reference update, checkpoint resume,
and the handoff to joint training. Two Lightning CPU workers were used for
distributed checks. Predictions agree with the single-worker run within
float32 tolerance; a stream-function constant can differ because its tiny
numerical gradients depend on reduction order. Eight-GPU execution remains
untested.

The complete package suite passed **378 tests and 335 subtests**, with six
CUDA tests skipped because no GPU was available.

## Lightning training check — 9 December 2026

The focused training run passed 18 tests and nine subtests on CPU. It checks
objective components, scheduling, checkpoint resume and all three model types.
Real two-process tests check disjoint shards, matching single-process updates,
validation reduction and synchronized FNO, SNO and LSNO parameters. Eight-GPU
execution has not been tested.

The full package suite passed 340 tests and 288 subtests, with six CUDA tests
skipped, before the final two training checks were added.

## Loss and rollout check — 9 December 2026

The focused loss and metric run passed 65 tests and 45 subtests on CPU; one
CUDA test was skipped. It compares step losses, rollout predictions, gradients
and an Adam update with the reference, including an LSNO with nonzero transport
and checkpointed gradients. It also checks the relative L2 training gradient,
analytical answers, transport pretraining, the full-trajectory metric, invalid
inputs and all three model output types.

## Data preparation check — 9 December 2026

The focused batching and data run passed 58 tests and 32 subtests on CPU. It
checks saved role separation, forecast frames, reproducible shuffling, partial
batches, two loading workers, and disjoint coverage across eight simulated ranks.
It also checks that the example split produces 1,024/128/128 records without
generating the full dataset. The complete suite result below predates these
changes; eight-GPU execution has not been tested.

## Result — 9 December 2026

The suite passed **248 tests and 229 subtests** with PyTorch 2.10.0,
neuraloperator 2.0.0 and Lightning 2.6.1 on CPU. Six CUDA tests were skipped
because no GPU was available.

The visualization checks compare plotted values and the full-plane tiling with
the actual windows and basis, including resolution transfer, and verify axis
labels, invalid inputs and PNG export. Rendered examples were also inspected.
The shearlet checks cover window normalization, empty bands, frequency cutoffs
and reference agreement. The learned convolution checks predictions and
gradients against the reference, transfer of weights, and synchronized updates
using two Lightning CPU workers.
Stream-warp checks compare initialization, nonzero velocities, maps and
gradients with the reference, including odd-height grids. They check periodic
sampling and constant flows, and train on two CPU workers with Lightning.
LSNO checks compare predictions, auxiliary outputs, gradients and one Adam
update with matched reference weights, including a finer evaluation grid. A
fixed-batch fit and a two-worker Lightning check exercise the composed model.
SNO checks verify that it uses neuralop's FNO blocks and shearlet convolutions.
They compare the non-spectral modules and predictions with FNO, and check
shearlet gradients, finer-grid transfer, a fixed-batch fit and two-worker
Lightning training.
The FNO checks compare predictions, gradients and an Adam update with neuralop,
restore checkpoints and fit a small fixed batch. Model configuration checks
cover JSON settings for all three models and reject malformed settings. Data checks use real Datum
preparations and saved group splits; metric checks use analytical answers.

The fixed-batch test is a learning sanity check, not evidence of forecasting
accuracy. CUDA, large datasets and multi-GPU execution have not been tested.
