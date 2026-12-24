# Tests

Run from the workspace root, with PyTorch, NumPy, neuraloperator 2.0.0,
Lightning 2.6, Matplotlib and pytest installed:

```sh
PYTHONPATH=operatorbench/src:datum/src MPLBACKEND=Agg python -m pytest -q operatorbench/tests
```

Relative-error, shared-spectrum and shearlet comparisons also use the local
`lsno-bench-github/lsno-bench` checkout. The [catalog](CASES.md) describes each
test and why it matters. The two-worker training checks also need local
networking; a sandbox that blocks socket creation must run those checks with
local IPC permitted.

## Package refactor — 23 December 2026

The refactor consolidates generated and Well loading through `load_source_case`,
model construction through `model_config.build_model`, and physical-unit
forecasting through `prediction.predict_trajectory`. Run/evaluation rendering
lives in the visualization package. Pretraining validates its data without
creating discarded rollout loaders; metric dictionaries retain the same
names, batch weights and distributed reductions.

All 30 generated-data contract checks now exercise the current source-case API.
The catalog preserves their numerical and identity expectations. PR01–PR08 add
independent checks for context-only prediction, static conditioning, inference
gradients, strict operator weights and valid saved normalization scales.
PT37–PT40 preserve invalid loader-option checks and verify the pretraining
metric dictionary against known objective values. Rendering tests still inspect
signed errors, physical times, filenames and saved image artifacts.

The complete package suite passed **1,027 tests and 749 subtests**, with
**6 CUDA-only skips**, in 403.83 seconds. It includes generated FNO/SNO/LSNO
training, distributed CPU workers, pretraining handoff, synthetic native Well
training, static conditioning, checkpoint resume, plots and independent-grid
evaluation. Local IPC was enabled for process tests. The environment used
Python 3.12.16, CPU PyTorch 2.9.1, Lightning 2.6.6, NumPy 2.3.5,
h5py 3.16.0 and neuraloperator 2.0.0.

The suite emitted 61 warnings about small Lightning test loaders/logging
intervals, one deliberately absent validation loader and forking a multithreaded
test process. Passing CPU process tests does not establish fork safety in every
server environment.

Run the complete regression suite from the workspace root with local IPC enabled:

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q operatorbench/tests
```

No numerical architecture, experiment configuration or saved-run schema changes
are part of this refactor. The obsolete `data.load_case` entry point and its
separate JSON format were removed; its callers now use `load_source_case`.
Production Well data and GPU throughput remain outside these CPU regressions.

## Well boundary baseline — 23 December 2026

All **60 new Operatorbench checks passed**:

| Suite | Checks | Contract |
| --- | ---: | --- |
| `test_static_data.py` | 30 | Explicit static selection, axis alignment, owned spatial storage, eager/lazy batching and generated-source assembly |
| `test_static_rollout.py` | 15 | Input order, unchanged conditioning at every step, gradients, full-grid loss and dynamic-only normalization |
| `test_well_baseline.py` | 15 | Native reads, exact training scales, predictions, saved policy, actual FNO training, plots and resume |

Run from the workspace root using the dependencies listed above and h5py:

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q operatorbench/tests/test_static_data.py \
  operatorbench/tests/test_static_rollout.py \
  operatorbench/tests/test_well_baseline.py
```

The environment used Python **3.12.16**, CPU PyTorch **2.9.1+cpu**,
NumPy **2.3.5**, h5py **3.16.0**, neuraloperator **2.0.0** and Lightning
**2.6.6**. Synthetic staircase files contain pressure channels, a boolean mask,
masked NaNs and larger held-out values. Their independently known training scales
are `[38, 76]`; the mask never enters those statistics or forecast targets.
An analytic conditioned model checks every prediction step and physical-unit
metrics. A real CPU FNO campaign fits, tests, renders both pressure channels,
resumes without refitting and leaves raw HDF5 bytes unchanged. Saved input/output
counts are `5 → 2`. The full-grid loss test establishes that the mask neither
clamps predictions nor removes cells from the objective.

Regression results include **49 adapter**, **44 data-configuration** and
**74 eager/lazy batching** checks. Data, experiment configuration, persistence
and trajectory-normalization checks passed **157 tests and 47 subtests**.
Rollout/training/normalization suites, including the 15 new rollout tests, passed
**95 tests**, with **5 CUDA-only skips and 50 passing subtests**. Datum's Well
configuration/reader/membership suites passed **165 tests and 143 subtests**,
including 16 new nonfinite-policy checks; see its test guide for their scope.
These groups overlap and are not a unique total.

The broader runner/evaluation/campaign group initially passed **217 tests**,
with **1 skip and 147 passing subtests**. Its six stale test calls were updated
for the current trajectory and plan APIs; both affected files then passed all
**47 tests and 99 subtests**. The remaining two failures were sandbox-denied
local sockets; both distributed CPU runner tests passed with local IPC enabled.
The 74 batching checks likewise passed with local IPC enabled. The complete
runner group was not repeated after the test-helper corrections.

These checks establish conditioning and the model-default boundary policy,
not physical boundary enforcement or reproduction of the complete Well
benchmark. Spatial nonfinite conversion occurs before this project's train-only
max-absolute scaling, while the upstream formatter converts after normalization.
Static conditioning is currently supported by FNO. Generated SNO/LSNO experiments
retain their existing unconditioned behavior. No production Well collection or
GPU throughput was tested. The new `data.json` schema is version 2; existing
schema-1 runs require a new run rather than migration.

## Runner integration — 23 December 2026

The runner now uses per-case generated or Well sources through training,
checkpoint evaluation, resume and plotting. The **59 new focused checks** passed:

| Suite | Checks | Contract |
| --- | ---: | --- |
| `test_case_data.py` | 31 | Common adaptation, official membership, eager generated data and exact replay |
| `test_training_sources.py` | 6 | Lazy/eager Lightning dispatch and loading controls |
| `test_experiment_source_files.py` | 10 | Saved snapshots, hashes and raw/output separation |
| `test_well_runner.py` | 8 | Actual Well FNO runs/campaigns, plots, train-only scales, resume and membership rejection |
| `test_runner_source_paths.py` | 4 | Comparison resume and output-path guards before writes |

The environment used Python **3.12.16**, CPU PyTorch **2.9.1+cpu**,
NumPy **2.3.5**, h5py **3.16.0**, neuraloperator **2.0.0** and Lightning
**2.6.6**. The catalog lists executable tests and independent expectations.
Run these focused checks from the workspace root:

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q operatorbench/tests/test_case_data.py \
  operatorbench/tests/test_training_sources.py \
  operatorbench/tests/test_experiment_source_files.py \
  operatorbench/tests/test_well_runner.py \
  operatorbench/tests/test_runner_source_paths.py
```

Tiny HDF5 files use different training and held-out magnitudes, with known
channel maxima. Real worker subprocesses train an FNO and evaluate its saved
checkpoint. Resume deliberately makes refitting fail if called and checks that
saved membership/statistics remain byte-identical. Adding a native shard must
fail before launch; raw-file snapshots prove that training writes no source data.
A complete Well comparison campaign also checks lazy train/validation plots,
official test-record identity and completed-run reuse without launching workers
or refitting scales. Metadata-only reader guards independently check that replay
does not probe Well trajectory arrays before batching.

Updated regression checks preserve generated FNO/SNO/LSNO training, generated
transport pretraining, multichannel waves, per-case fold campaigns, saved plots
and independent generated-data evaluation. Three two-process CPU runner checks
passed outside the sandbox with local sockets available. Configuration checks
cover the removal of global split/rollout settings and cross-case raw/output
path collisions. All six example configurations validate without loading data.

The broad regression run completed with **943 passed, 6 CUDA-only skips and
690 passing subtests**. Three test failures were found while migrations were
still being completed: one test read removed global split settings, and two
expected the unimplemented `forced_navier_stokes` generator to succeed. The
configuration test now parses the canonical cases; the generator tests assert
the unsupported-recipe error. Focused reruns passed all three corrected checks.
A final configuration/path run passed **100 tests and 97 subtests**, including
the two new cross-case path checks and four comparison path checks. The new
comparison-image output guard also passed its focused regression. The complete
suite was not repeated after these corrections.

These tests use small synthetic HDF5 files, not downloaded production Well
collections. GPU throughput, eight-GPU execution, model boundary suitability and
Well random-window pretraining remain unverified or unsupported. The reader
still loads complete source trajectories before field/frame selection. Raw
identity snapshots detect membership changes, not same-identity changes to
numerical values. Existing saved runs need the current configuration and
`data.json` schema; no legacy-run migration is implemented.

## Train-only normalization on demand — 23 December 2026

All **45 checks passed**, with no skips: **30 new checks** (LN01–LN30) and
**15 existing normalization checks**. The environment used Python **3.12.16**,
CPU PyTorch **2.9.1+cpu**, NumPy **2.3.5** and h5py **3.16.0**. Executable test
names, inputs and rationales are recorded in the catalog.

These checks require CPU PyTorch and NumPy; the synthetic Well integration also
requires `h5py`. They do not require Lightning or NeuralOperator. From the
workspace root:

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests python -B -m unittest test_normalization test_trajectory_normalization -q
```

The fitting function verifies the explicit training role before source I/O.
Analytic channel extrema and guarded readers check that only selected training
fields and frames contribute. Layout comparisons protect channel meaning across
records; weak references check that adapted arrays are released before the next
record loads. Native HDF5 fixtures exercise official membership and reuse of the
training scales for held-out values. Existing eager normalization remains part
of the focused run.

A local CPU timing compared the complete previous eager fit (full finite scan,
absolute-value tensor and channel reduction) with the new shared signed-extrema
fit. For float32 shape `(1, 32, 128, 128, 4)` on 16 Torch threads, after three
warmups, the medians of nine runs were **7.823 ms** and **2.777 ms** respectively;
outputs were exactly equal. This measures one already-loaded synthetic tensor,
not HDF5 loading, GPU fitting or end-to-end training. Noncontiguous eager inputs
may still need a reshape copy; adapted on-demand arrays are contiguous.

Fitting remains sequential and its reader still loads a complete trajectory
before field/frame selection. The normalization functions retain their existing
finite-value checks. On-demand runner integration, persistence/replay of the
fitted statistics and GPU training throughput are outside this unit.
The HDF5 fixtures use synthetic fields; no downloaded production datasets or
full Lightning training run were tested here.

## Lazy rollout batching — 23 December 2026

The batching suites require PyTorch and NumPy; the synthetic Well integration
also requires `h5py`. They do not require Lightning or NeuralOperator. Run from
the workspace root:

```sh
PYTHONPATH=operatorbench/src:datum/src python -B -m unittest discover -s operatorbench/tests -p 'test*batches.py' -q
```

All **74 checks passed** with no skips: **46 lazy-batching checks** (LB01–LB46)
and **28 existing eager-batching checks**. The environment used Python
**3.12.16**, CPU PyTorch **2.9.1+cpu**, NumPy **2.3.5** and h5py **3.16.0**.
Two stale references to the removed `examples/experiment.json` were corrected
to use `tests/fixtures/single_experiment.json`; generated data loading receives
only that fixture's data and rollout sections.

The lazy-batching checks cover explicit shared layouts, exact role membership,
semantic mismatches across batches, deferred reads, tensor storage sharing and
worker execution. Actual process tests verified a picklable reader with spawn,
generated-record mappings and the Well HDF5 reader with fork, and worker PID
reuse across epochs. Worker tests require local interprocess communication;
they must run outside a sandbox that blocks the multiprocessing resource-sharing
socket. Python warned about forking a multithreaded parent during the combined
suite; these passing CPU tests do not establish fork safety in an arbitrary
training application or server GPU throughput.

Full training, train-only normalization of lazy sources, window pretraining,
checkpoint replay and runner integration remain outside this batching unit.
The Well reader still loads all stored fields and times for each requested
trajectory before adaptation. Bounded prefetch does not make those source
reads smaller, and synthetic fixtures cannot predict production data throughput.

## Record adaptation and on-demand access — 23 December 2026

All **49 trajectory checks passed** with Python **3.12.16**, NumPy **2.3.5**
and h5py **3.16.0**, with no skips. The existing **44 data-configuration checks**
also passed. Test IDs TRJ01–TRJ49 and their rationales are recorded in the catalog.

The focused trajectory tests use NumPy and Datum. The local HDF5 integration
checks also require `h5py`; no Well download or training framework is needed.
Run from the workspace root:

```sh
PYTHONPATH=operatorbench/src:datum/src python -B -m unittest discover -s operatorbench/tests -p test_trajectories.py -q
```

Hand-computed values check axis and channel packing on rectangular grids.
Other checks cover field alignment, physical timestamps and units, metadata,
independent output arrays, and invalid forecast fields. Instrumented readers
check that constructing or measuring a dataset reads nothing, each access
reads just its requested record, identities match, and failures propagate.
Tiny generated preparations and local HDF5 fixtures exercise the actual Datum
interfaces and their saved or official memberships.

The HDF5 fixtures exercise both supported dataset selectors with synthetic
fields; they do not validate downloaded production files or the upstream field
inventory, boundary physics or model suitability of either dataset.

This unit does not test training, multiprocessing workers, batch compatibility,
normalization or model boundary handling. The existing generated runner has
not been changed. Well reads still materialize one complete trajectory before
frame selection; generated preparations still load their record catalog eagerly.

## Data source declarations — 23 December 2026

All **44 focused checks passed** with Python **3.12.16** and NumPy **2.3.5**.
The new README examples also passed: the generated example prepared and
reloaded 12 trajectories with three saved folds, and the Well example parsed
without dataset access. Test IDs DCFG01–DCFG44 and their rationales are recorded
in the catalog. The training dependencies were unavailable in this environment,
so the existing training suite was not rerun.

The focused configuration checks use Datum and NumPy without PyTorch,
NeuralOperator, Lightning or an HDF5 backend. Run them from the workspace root:

```sh
PYTHONPATH=operatorbench/src:datum/src python -B -m unittest discover -s operatorbench/tests -p test_data_config.py -q
```

These checks cover explicit generated/Well source declarations, compatible split
policies, ordered field/fold selection, initial frame counts, immutable inputs
and path joining without dataset inspection. Small generated preparations
exercise the parsed declarations with actual Datum generation and saved splits.
Parsing the current campaign checks preservation of its declared scientific
settings, independently of model execution.

The full training suite is outside this configuration unit. The declarations
do not yet connect Well records to the experiment runner; normalization,
checkpoints and boundary behavior require later units. Record adaptation and
on-demand access are covered by the separate trajectory unit above.
The existing campaign JSON has 15 cases while its README lists 16; this unit
preserves the currently declared cases and does not repair that discrepancy.

## Independent resolution and horizon evaluation — 14 December 2026

Fourteen focused evaluation tests passed. They check data independence, forecast
length, normalization, solver settings, sampled GIF frame labels, multi-model
GIF fields, errors and color limits, and a CPU
evaluation of FNO, SNO and LSNO at a larger grid and longer horizon, including
GIF generation. They do not exercise CUDA or a server run.

```sh
PYTHONPATH=operatorbench/src:datum/src MPLBACKEND=Agg python -m pytest -q operatorbench/tests/test_evaluation.py
```

## Model comparison — 10 December 2026

Sixteen focused tests cover the summary calculations, error bars, table values,
compatibility checks and saved normalized FNO and LSNO checkpoints evaluated on
CPU after moving the problem folder. They do not exercise CUDA or a server run.
The two focused table tests also passed after switching mean square and
enstrophy to scientific notation.
Three curve tests passed after aligning markers with error bars, including the
final forecast step.

```sh
PYTHONPATH=operatorbench/src:datum/src MPLBACKEND=Agg python -m pytest -q operatorbench/tests/test_model_comparison.py
```

## Normalization progress — 10 December 2026

The runner progress suite passed 18 tests. A focused run passed five tests
covering scale messages for workers, saved inspection plots and multi-model
comparisons, including disabled normalization. The plot checks train small CPU
models; they do not exercise multi-GPU execution.

```bash
PYTHONPATH=operatorbench/src:datum/src MPLBACKEND=Agg /tmp/operatorbench-validation/bin/python -m pytest -q operatorbench/tests/test_runner_progress.py
PYTHONPATH=operatorbench/src:datum/src MPLBACKEND=Agg /tmp/operatorbench-validation/bin/python -m pytest -q operatorbench/tests/test_runner_progress.py operatorbench/tests/test_comparison_runner.py -k 'normalization_scales or prediction_denormalization or disabled_normalization or saved_inspection_reports_scaling or saved_comparison_reports_each_models_scaling'
```

## Saved normalization workflow — 10 December 2026

The focused normalization, training and saved-run workflow passed 37 tests and
two subtests on CPU. They cover training-only statistics, separate validation
and test leakage checks, pretraining and joint checkpoints, physical-unit
predictions and metrics, changed-statistic rejection and checkpoint mismatch.
A separate interrupted-run test confirms that resume reuses the saved scale.
The multi-model comparison checks include three trained models and their saved
normalization paths. A two-worker CPU run covers normalized pretraining,
joint training and testing. Eight-GPU and SLURM execution were not tested.

## Normalization in the training module — 10 December 2026

The focused training and normalization run passed 42 tests and eight
subtests on CPU; five tests were skipped. It checks normalized training inputs
and losses, a Lightning optimizer update, physical-unit validation and test
metrics, and scale restoration through module checkpoint state. The experiment
runner does not yet fit or supply normalization scales.

## Data scaling — 10 December 2026

Fourteen focused tests and two subtests passed on CPU. They check fitted
per-channel scales, normalization and restoration, input ownership, invalid
values and numerical overflow. These standalone checks do not yet exercise
training, checkpoint restoration or saved normalization statistics.

## Checkpoint initialization messages — 10 December 2026

Twenty-nine focused checkpoint and progress checks passed on CPU. They cover
fresh starts, resumes with and without local checkpoints, pretrained transport
initialization, and the joint checkpoint taking precedence after resume. The
message tests use stub trainers; they do not exercise an eight-GPU job.

## Runner progress messages — 10 December 2026

Eight focused checks passed for data generation and loading messages,
rank filtering, checkpoint paths, training stages and plot destinations. The
runner checks passed 49 tests and two subtests; two local distributed checks
initially could not open sockets in the sandbox, then both passed with local
socket access. Three comparison-runner checks also passed on CPU. These checks
do not verify output from an eight-GPU or SLURM job.

## Fold comparison order — 10 December 2026

Four focused checks and three subtests passed on CPU. They verify that each
fold's comparison follows all configured model runs, uses the fold's saved
test group and each model's best validation checkpoint, and shows signed errors.
The ordering check records calls; the other checks use small trained models.

## Visualization refactor — 10 December 2026

The rollout, metric-plot and comparison-runner checks passed 49 tests and 35
subtests on CPU. They include saved-run plotting, signed errors in each model's
comparison row, animated prediction and error values, and loss-curve metrics.
The visualization tests passed separately with an additional check that GIF
errors cannot overflow silently: 17 tests and 12 subtests. These small CPU runs
do not check an existing server job or multi-GPU execution.

## Saved model plots — 10 December 2026

The comparison runner checks passed 30 tests and 23 subtests on CPU. They
include real small-model training, loss plots, train and validation GIFs and
error panels, saved-model comparisons, plotting without retraining, run locking
and resumed metrics. GIF checks verify the displayed numerical fields,
predictions and signed errors at every selected step.
The single-run checks passed 34 tests and two subtests; two distributed-worker
checks were deselected because local network sockets are blocked in the sandbox.
These checks do not verify eight-GPU training or an active server job.

## Checkpoint scope — 10 December 2026

Twelve focused checkpoint checks cover fresh training, resume with or without
the selected run's checkpoint, separate pretraining, and checkpoint links to
other runs. Plotting checks also reject linked runs from another problem or
fold. Three small CPU runs cover fresh FNO training, LSNO pretraining and joint
training, and resume after interrupted evaluation. These checks validate paths
and links; they cannot identify a checkpoint copied into the correct directory
or reproduce the reported server run without its files.

## Campaign configuration and resume — 10 December 2026

The configuration and all-experiment tests passed 57 tests and 110 subtests.
Seven focused automatic-setting and resume checks passed after adding the
explicit automatic warp-smoothing option.
The comparison runner passed 16 tests and 14 subtests, including a small run
of all three models, plotting, resume and reuse of checkpoints from an
equivalent older plan. The single-run configuration and file checks passed
69 tests and 14 subtests. The full runner file passed 36 tests and two
subtests, including the two distributed CPU worker checks. The distributed checks used
PyTorch 2.10 with local networking; PyTorch 2.6 reported `Invalid scalar type`
in Gloo's model broadcast for these tests. Eight-GPU execution was not tested.

## Explicit comparison model settings — 10 December 2026

Five standard-library checks exercised the actual configuration and runner
resolution functions with stand-in model constructors. They checked the
automatic schedules on 64, 128 and 256 grids and compared resolved settings
against the preceding configuration for all three models on one- and
two-channel fields. The PyTorch, NeuralOperator and Lightning tests were not
rerun because those dependencies are unavailable in this environment.

## Configurable training loss — 10 December 2026

The campaign selects MSE and forwards `training.loss` to joint training and
transport pretraining. A standard-library check of the configuration and the
runner's two constructor functions passed four checks for MSE, relative L2
and the new run name. The PyTorch test suite was not rerun in this environment
because its training dependencies are unavailable.

## Forced-flow campaign case — 10 December 2026

The all-experiments checks passed 17 tests and 92 subtests on CPU. They cover
case selection, the configured generation settings, model shapes at 64×64,
and a small prepared forced-flow dataset with disjoint roles. The small test
uses a reduced grid and fewer integration steps; it does not establish the
runtime or numerical convergence of the full configured generation. Eight-GPU
training and SLURM execution were not tested.
Three forced-flow-specific tests then passed separately, including the check
that the first two saved physical times are one and two.

## Joint-training gradient diagnostic — 10 December 2026

The joint-training and rollout tests check that a nonfinite gradient or
overflowing gradient norm stops training before the optimizer changes weights,
and that finite gradients retain the same update. Two-rank CPU tests include a
NaN originating on one rank. These checks do not reproduce the reported
eight-GPU diffusion failure or identify the operation that caused it.

## Nonfinite rollout diagnostic — 10 December 2026

The focused loss, training and pretraining checks passed 87 tests and 78
subtests on CPU, with six skips and two distributed tests deselected. They
include checks that nonfinite predictions report the first forecast step,
batch sample and NaN/infinity counts. This does not reproduce the reported
eight-GPU diffusion failure or determine its cause.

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
