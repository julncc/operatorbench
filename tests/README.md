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

## Targeted Well training benchmark — 25 December 2026

`test_training_benchmark.py` checks the timing arithmetic and output protections
of `examples/benchmark_well_training.py`. BMT01–BMT07 use explicit trial strings,
known percentile values and declared rank counts: 24 windows in three seconds
plus 16 windows in five seconds must give 40 / 5 = 8 global windows per second.
Empty, nonfinite and negative timings are rejected. BMT08–BMT13 verify separate
benchmark output directories, both directions of saved-run/raw-tree overlap,
all configured raw sources and nested symbolic/hardlinked artifact rejection.
Existing file names and bytes remain unchanged during these validation checks.
BMT14–BMT17 use controlled clocks to check exact CPU fetch/transfer/update scopes,
warmup exclusion and visible errors for missing or repeated phases.
BMT18 drives two batches through mocked CUDA events that reject premature
timing reads. Only the beginning and end boundaries synchronize; known device
intervals are read after the final drain. This checks event lifecycle without
claiming execution on CUDA hardware.

`test_training_benchmark_pipeline.py` adds real native HDF5 and model execution.
BMP01–BMP02 train small LSNO models for both supported datasets, retain actual
partial-batch window counts and verify warmup/zero-warmup timing. Saved
normalization is reused, only the training role is read, and original source
and saved-run bytes remain unchanged. BMP03 runs the public CLI in separate
processes and checks both requested trials and their throughput arithmetic.
BMP04 runs one actual `spawn` loader worker. BMP05 launches two CPU/Gloo ranks
and verifies both reports, padded training assignments and global throughput.

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q operatorbench/tests/test_training_benchmark.py

PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q operatorbench/tests/test_training_benchmark_pipeline.py
```

The final combined run passed **23 tests and 26 subtests** in 48.48 seconds,
without skips. It includes the unit checks, both native HDF5 datasets, public
CLI sweep, actual spawned loader and two CPU/Gloo ranks in one IPC-enabled run.
Two normal low-worker-count warnings remain. The sandbox's original DDP attempt
was denied socket access; the final IPC-enabled run completed successfully.

Unit checks verify arithmetic, profiling bookkeeping and filesystem validation;
the pipeline checks additionally perform actual CPU training on synthetic native
HDF5 files. They do not read production datasets or measure target-server
throughput. Mocked event timings do not validate CUDA hardware or NCCL behavior.
GPU memory, device timings and performance require running the benchmark on the
target server.

## Pretraining diagnostic plots and seed curves — 25 December 2026

Saved histories retain `pretrain/loss`, `pretrain/task` and `pretrain/velocity`
from the separate pretraining logger. Numeric logger versions replace resumed
epoch tails independently for joint training and pretraining. All three
pretraining diagnostics must share their recorded epoch axis; absent histories
stay empty. Nonfinite epoch values are rejected, while zero-valued diagnostics
and epoch zero remain valid.

Dedicated `pretraining.png` plots show total objective, one-step prediction loss
and weighted velocity penalty. Model plots live under `plots/`; campaign and
aggregate plots live beside their existing `loss.png`. Existing CSV columns stay
unchanged while `loss_curves.csv` gains the three pretraining metric rows for
LSNO. Aggregation averages each epoch across the explicit seeds and uses
population SD (`ddof=0`). Pretraining axes must agree across seeds independently
of joint axes. Enabled stages require complete logs; unexpected logs for a
disabled stage are rejected before aggregate publication. FNO/SNO receive no
invented pretraining values or curves.

| Cases | Contract |
| --- | --- |
| PD01–PD06 | Epoch zero, zero values, numeric resume order, independent stage tails, unrelated logger versions and complete finite diagnostic histories |
| PD07–PD10 | Correct three-panel values/labels, standalone pretraining publication, joint replotting and explicit missing-history errors |
| PSR01–PSR06 | Hand-computed seed means/SDs, independent stage axes, actual PNG publication, missing/partial/misaligned stage rejection, resumed values and disabled-stage conflicts |
| PCP01–PCP02 | Actual Well campaign CSV/PNG publication and protection against an aggregate pretraining image linked to raw data |
| WPT13–WPT14 | Real native pretraining image saved before an intentional joint failure, plus automatic separate stage figures for both datasets |

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q \
  operatorbench/tests/test_pretraining_diagnostics.py

PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q \
  operatorbench/tests/test_pretraining_seed_reports.py \
  operatorbench/tests/test_seed_reports.py

PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q \
  operatorbench/tests/test_pretraining_plot_pipeline.py \
  operatorbench/tests/test_well_pretraining.py::NativePretrainingRunnerTests
```

The completed focused verification covers **104 distinct passing test methods
and 76 subtests across separate runs**. The clean plotting, campaign, saved-loss,
progress and output-protection regression passed **68 tests and 54 subtests** in
11.20 seconds. New and existing seed-report checks passed **28 tests and eight
subtests** in 12.99 seconds. The real native runner batch contributed another
**eight passing tests and 14 subtests**, including both datasets and resumed
Helmholtz training. These counts do not add repeated PD or PCP checks twice.

Most new checks use explicit logger CSVs with real readers, tables and PNG
renderers. The native runner checks also perform actual CPU transport and joint
training, decode both saved stage figures and capture a complete pretraining PNG
before a deliberate joint-worker failure. The new aggregate image is tested
against raw-data aliases with exact input bytes and directory membership.
Diagnostic values describe logged training units and the weighted penalty,
rather than new physical test metrics. The full package suite, production
training throughput and GPU/NCCL behavior were not tested in this unit.

## LSNO grid validation before training — 25 December 2026

LSNO construction checks its fixed runtime grid before allocating transport or
shearlet layers. Fourier modes require `height >= 2*warp_modes` and
`width//2 + 1 >= warp_modes`. Each Gaussian radius `ceil(3*effective_sigma)`
must fit its current axis after scaling explicit training-grid sigmas.
Automatic sigmas retain their current-grid rule. Invalid settings raise clear
errors; modes and smoothing scales are never reduced automatically.

LGP01–LGP17 cover independent height/width constraints, even and odd real-FFT
widths, exact executable boundaries, automatic sigmas, per-axis resolution
scaling, numerical overflow/underflow and mode type/range errors. A guarded
constructor check verifies rejection before layer allocation. Accepted cases
check unchanged parameters; small forward passes also preserve the known frame
at zero initialization.
LCP01–LCP02 place LSNO last in an FNO/SNO/LSNO comparison, construct models for
real, and guard every training entry point. Invalid modes and scaled sigmas
must fail before any model run or comparison campaign directory is created.
Generated preparation may already exist because its grid defines preflight.

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q \
  operatorbench/tests/test_lsno_preflight.py

PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q \
  operatorbench/tests/test_lsno_comparison_preflight.py \
  operatorbench/tests/test_lsno.py \
  operatorbench/tests/test_stream_warp.py \
  operatorbench/tests/test_native_models.py \
  -k 'not lightning_distributed_training_synchronizes_weights'
```

Before the fix, both comparison regressions failed in 4.36 seconds: invalid
LSNO construction passed preflight and reached the guarded first FNO run. After
the fix, the constructor suite passed **17 tests and ten subtests** in 2.06
seconds without skips. The comparison and existing LSNO/StreamWarp/native-model
regression run passed **76 tests and 48 subtests** in 5.65 seconds, with three
skips and one deselection. Two skips require CUDA; the other requires local
networking for StreamWarp distributed execution. LSNO's unchanged two-CPU
distributed training test was explicitly deselected. LM28/LM29 retain zero
regularization/alignment acceptance using two modes on their eight-by-eight grid.

These checks use small CPU models and generated preparations. The new comparison
regressions launch no trainers. This unit does not validate production training
throughput, CUDA/NCCL behavior or scientific forecast accuracy.

## Native Well spawn and forkserver workers — 25 December 2026

WWC01–WWC04 verify actual native HDF5 loading in serialized DataLoader workers.
Both supported datasets use two five-frame trajectories per official role on an
asymmetric 8-by-6 grid. Joint training retains all two-step sliding windows;
transport pretraining retains all one-step starts. Validation and test retain
their complete three-frame targets. Independent native tensor slices and the
zero-worker path give exact expected dynamic values and static Helmholtz masks.
Immutable in-memory Datum Record mappings still fail serialization preflight;
the loader does not silently switch their start method.

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q operatorbench/tests/test_well_worker_contexts.py
```

The focused run passed **four tests and 18 subtests** in 30.11 seconds on Linux
with local IPC enabled. Both `spawn` and `forkserver` ran, with no skips. Existing
lazy-batching checks outside `WorkerIntegrationTests` separately passed **41
tests and 59 subtests**; these retain closure-reader and default-spawn rejection.
The worker tests disable persistence, set a finite queue timeout and explicitly
shut down each iterator. Tensor transfers require local resource-sharing sockets;
an IPC-restricted sandbox stalled during that transfer and was stopped before
rerunning with IPC access. A queue timeout cannot bound a blocked socket handoff.

These synthetic fixtures verify process interoperability, exact batches and
official membership. They do not measure downloaded-dataset throughput or test
CUDA, NCCL, distributed training, persistent-worker reuse or optimizer updates.
Unavailable start methods are skipped on other platforms. No production files
are modified or downloaded.

## Zero reference channels in peak diagnostics — 25 December 2026

Final-frame peak ratios average only channels with nonzero reference peaks,
separately within each trajectory. Every trajectory then has equal weight in
the reported mean and population standard deviation. Eligibility depends only
on reference values, so all models and seeds use the same channel subset. Mean
square and forecast errors still include every channel. There is no epsilon
denominator or invented ratio for an undefined channel. An entirely zero
reference frame remains undefined and is rejected.

MC23–MC25 verify exact multichannel predictions, false values in a zero-reference
channel, and independent trajectory weighting with different eligible-channel
counts. MC02 retains all-zero-frame rejection. The focused statistics run passed
**nine tests and two subtests** in 5.83 seconds. Existing seed and physical report
regressions passed **54 tests and 22 subtests** in 16.71 seconds. These checks
exercise reporting arithmetic and formats without training new models.

ZCR01–ZCR03 passed **three tests and three subtests** in 8.64 seconds. Synthetic
native Helmholtz files have zero imaginary pressure only in the test role;
training and validation fields stay nonzero. Exact forecasts produce zero
errors and real tables, PNGs and GIFs. False imaginary forecasts retain positive
full and per-step errors. Actual model reports for three models and two seeds
also pass through the saved-report aggregator with finite metrics and plots.
Only checkpoint/model restoration and prediction are replaced by deterministic
test forecasts; native reading, metric arithmetic and output writers are real.

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests MPLBACKEND=Agg \
python -B -m pytest -q operatorbench/tests/test_model_comparison.py \
  -k 'final_statistics or peak_ratio or mean_square_standard_deviation'

PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests MPLBACKEND=Agg \
python -B -m pytest -q \
  operatorbench/tests/test_zero_channel_reports.py \
  operatorbench/tests/test_seed_reports.py \
  operatorbench/tests/test_physical_reports.py
```

## Raw data and output protection — 25 December 2026

Experiment entry points validate output roots and existing artifact trees before
locks, training, resume or reporting can write. Symbolic links, dangling links,
multiply linked files, nonregular entries and destinations outside the declared
output tree are rejected. Raw Well input trees cannot overlap output trees.
Validation preserves original path components before normalizing `..`, so an
alias cannot disappear during configuration resolution. Text and NumPy reports
use atomic replacement; temporary reports and resolved configurations stay in
the output tree. Preparation locking uses the parent directory descriptor and
creates no sibling lock file. Only sibling preparation phases serialize;
training remains independent.

| Cases | Contract |
| --- | --- |
| ROUT01–ROUT06 | Explicit roots, raw exclusion, live/dangling/deep aliases, hardlinks and FIFO rejection |
| ROUT07–ROUT14 | Both native datasets, prediction and plot paths, scalar/array reports, cache confinement, safe reruns and seed aggregation |
| ROUT15–ROUT23 | Direct PNG/GIF and physical-array writers, hardlinks, successful atomic publication and cleanup after writer/commit failures |
| ROUT24–ROUT26 | Plotting a raw directory creates no lock; configuration parsing rejects root aliases and aliases hidden before `..` |
| TOP01–TOP11 | Lock, logger and checkpoint destinations cannot follow linked files or directories; valid CPU training still writes its artifacts |
| TOP12–TOP20 | Configured run trees and worker-result destinations are checked before data/status side effects, including hardlinks and unrelated sibling lock files |
| TOP21–TOP26 | Nested comparison paths, explicit root aliases, directory-descriptor locking, real subprocess exclusion and exception release |

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q \
  operatorbench/tests/test_report_output_paths.py \
  operatorbench/tests/test_training_output_paths.py
```

The safety checks compare exact source bytes and complete directory membership,
including linked targets outside the output folder. Both native problems also
complete real report reruns with PNGs, GIFs and NumPy exports. Atomic-publication
tests deliberately fail a writer and its final replacement to verify that old
reports survive and temporary files are removed. Writers are coordinated by the
runner; these checks do not protect against unrelated processes replacing paths
while a stage runs. No production collection or GPU is required.

Verification passed:

- Configuration, case paths, physical/seed reports and plotting regressions:
  **195 tests and 93 subtests**, 18.61 seconds.
- Final artifact/report checks, including all **52 new safety tests**, real native
  report reruns, saved-model comparison and experiment files: **140 tests and
  26 subtests**, 89.46 seconds.
- Both native datasets through actual FNO/SNO/LSNO training, full reporting and
  transport pretraining: **16 tests and 52 subtests**, 159.09 seconds. The one
  distributed test initially skipped by the sandbox subsequently passed with
  local IPC enabled: **one test**, 4.74 seconds.
- Progress-message isolation after adding worker output validation: **18 tests
  and eight subtests**, 4.42 seconds.
- Existing runner/training checks: **72 passes and 13 subtests** with actual CPU
  distributed execution. The unchanged RU20 test still expects uneven splits to
  be rejected, which conflicts with the implemented padding contract.

The full suite was not rerun after this fix. RU20 and the earlier audit's SR13
logging assertions remain outside this output-protection unit. Production
files, GPU/NCCL behavior and throughput were not exercised.

## Source-independent transport pretraining — 25 December 2026

Transport pretraining accepts eager generated data and lazy Well `SourceCase`
inputs. It shares the joint loader's window indexing, one recent trajectory per
lazy worker, source reads within each batch, static conditioning, execution
controls and distributed padding. Its forecast is always one step at stride
one, independently of joint rollout settings. Only training trajectories enter
optimization. Static fields remain unscaled; dynamic histories and targets use
the run's saved training-only scale. The transport objective and optimizer are
unchanged.

The runner and comparison parsers accept Well pretraining. The server driver
exposes it with `--pretrain-epochs N`, retaining disabled pretraining when that
option is absent. FNO and SNO continue to bypass the transport stage.

| Cases | Contract |
| --- | --- |
| EC37, CC34 | Enabled pretraining accepts native or mixed source declarations without reading data or changing per-case membership policies |
| TS08, TS11–TS12 | Worker dispatch forwards the source and execution controls; preflight validates separate one-step transport windows with padding |
| WRUN28–WRUN29 | The CLI persists requested transport epochs and rejects nonpositive durations before writing artifacts |
| PT06, PT42–PT48 | Shared padded windows, eager/lazy source setup, train-only cached reads, static pairing, execution controls, dynamic-only normalization and tuple validation |
| WPT01–WPT05 | Both native layouts, metadata-only setup, exact one-step starts, training-only reads, scale/mask handling and uneven rank populations |
| WPT06–WPT11 | Both problems through actual pretrain → joint → test workers, frozen core then restored core updates, saved scales/official roles, interrupted resume and unchanged native bytes |
| WPT12 | Real two-rank CPU pretraining with padded lazy Helmholtz windows, static conditioning and joint handoff |

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q \
  operatorbench/tests/test_experiment_config.py \
  operatorbench/tests/test_comparison_config.py \
  operatorbench/tests/test_training_sources.py \
  operatorbench/tests/test_train_well_script.py::WellDriverConfigurationTests \
  operatorbench/tests/test_pretraining.py \
  operatorbench/tests/test_well_pretraining.py \
  operatorbench/tests/test_runner.py::CheckpointScopeTests \
  operatorbench/tests/test_runner.py::RunnerTests::test_lsno_pretraining_and_joint_training_finish \
  operatorbench/tests/test_runner.py::RunnerTests::test_two_cpu_workers_complete_lsno_pretraining_and_training
```

The focused runs passed **189 distinct tests**: configuration/dispatch/CLI,
80 tests and 50 subtests in 5.04 seconds; generated comparison/runner/checkpoint
regressions, 49 tests and eight subtests in 45.17 seconds; transport regressions,
48 tests and 59 subtests in 5.85 seconds; native Well checks, 12 tests and 28
subtests across 4.37-second window, 33.54-second runner and 4.64-second distributed
runs. The completed distributed checks used approved local IPC, with no skips.
The transport regressions retain reference-objective/optimizer agreement,
checkpoint resume and distributed-to-joint handoff. CLI help and source
syntax/whitespace checks passed. Native fixtures are small; these checks do not
measure production GPU throughput or train on downloaded Well data.

## Distributed padding — 25 December 2026

Joint training accepts window counts that do not divide the rank count. Its
seeded order repeats only the prefix needed for equal rank lengths. Held-out
roles similarly pad execution, with explicit boolean validity identifying which
assignments contribute to metrics. Original record/group membership and
train-only normalization are unchanged.

Validation and test sum errors and valid counts in float64, synchronize once
per epoch with SUM, and divide before publishing checkpoint metrics. This
avoids both counting duplicates and rounding an integer count during a backend
mean reduction. Padding-only ranks still execute forwards and join the reduction.

| Cases | Contract |
| --- | --- |
| BT12, BT29, LB27 | Uneven eager/lazy setup, no setup reads, nine validation trajectories on eight simulated ranks, original membership and validity masks |
| SW20–SW21, SW24–SW29 | Equal padded training lengths, seeded prefix repeats, tiny populations, explicit truncation, RNG isolation and ordinary single-start ordering |
| DPAD01–DPAD08, DPAD15 | Valid-only normalized MSE and physical L2, full forward execution, static conditioning, float64 population counts, malformed masks and empty-global-population rejection |
| DPAD09–DPAD14 | Real two-rank CPU validation/test with uneven or singleton roles, partial batches and best-checkpoint scoring |
| DPAD16 | Real two-rank, two-epoch training with nine sliding windows plus one repeat, equal optimizer steps, changing epoch order and synchronized weights |

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q \
  operatorbench/tests/test_batches.py \
  operatorbench/tests/test_lazy_batches.py \
  operatorbench/tests/test_windows.py \
  operatorbench/tests/test_training.py \
  operatorbench/tests/test_training_normalization.py \
  operatorbench/tests/test_training_sources.py \
  operatorbench/tests/test_window_workflow.py \
  operatorbench/tests/test_distributed_padding.py
```

The focused runs passed **175 distinct tests**. The batching/window/normalization
run passed 114 tests and 96 subtests in 9.60 seconds; training, normalization,
source and real workflow regressions passed 55 tests and 13 subtests in 17.28
seconds; the new padding tests passed 15 tests and five subtests in 5.01 seconds.
The additional padded-training case passed in 4.57 seconds.
The ten normalization tests occur in both regression runs. Worker and distributed
checks ran with local IPC permitted after sandboxed workers stalled waiting on
result queues. No checks were skipped in the completed runs. These are CPU and
simulated-rank checks; actual eight-GPU throughput was not measured.

## Complete train_well command — 25 December 2026

The driver help and progress messages describe training, complete-test scoring,
model comparisons and seed aggregation as one command. WFULL01–WFULL05 run the
actual `main()` entry point on both native problems with default physical
metrics enabled, including the acoustic harmonic diagnostic. Only model sizes
are reduced; training, checkpoint restoration, prediction, physics, plots/GIFs
and aggregation all use the real implementations.

The fixture uses one seed, one CPU epoch and six independently trained
FNO/SNO/LSNO models. The flow grid has descending uniform y coordinates; the
acoustic file includes constant frequency metadata. Checks cover completed
validation-best checkpoints, every official test trajectory and remaining
forecast step, physical arrays and result tables, PNG/GIF output, aggregate
comparisons and unchanged native file bytes.

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q operatorbench/tests/test_well_full_pipeline.py
```

This test closes the gap between separate real-training tests and physical
report tests with deterministic prediction mocks. Its small synthetic native
collections establish pipeline correctness, not production GPU throughput or
native-resolution memory requirements.

The complete CLI check passed **five tests and 24 subtests in 114.28 seconds**,
including all six real fitted models with default physical diagnostics and
rendered forecast/metric output. The existing physical-driver integration
checks also passed **14 tests and three subtests in 10.28 seconds**. The revised
CLI help, source syntax and changed-file whitespace checks passed. No
production training or data downloads were performed.

## Selectable physical diagnostics — 25 December 2026

The Well server driver selects diagnostics through a per-dataset JSON profile,
records the resolved selection, and evaluates the physical-unit forecasts from
the existing test pass. Numerical computation, metric selection, reporting and
plotting have focused modules. The profiles do not participate in training,
normalization or checkpoint selection. Existing direct calls can disable
physical scoring; generated experiments retain their ordinary evaluation path.

| Test IDs | Scope |
| --- | --- |
| PGRID01–PGRID15 | Physical cell areas, ascending/descending axes, uniform-grid validation, periodic/open derivative stencils and explicit two-cell behavior |
| FLOW01–FLOW29 | Independent mass/momentum/energy integrals, vorticity/enstrophy, Favre mean-shear removal, positivity, thermodynamic parameters and complete temperature bins |
| ACOU01–ACOU24 | Complex amplitude/weighted wrapped phase, fluid masks, pressure-power integrals and analytic harmonic residuals with native time intervals |
| PSEL01–PSEL15 | Explicit selections, source-specific defaults, disabled profiles, parameter requirements, copying and typo rejection |
| PHYR01–PHYR32 | Signed observables, nonnegative errors, scalar/curve seed reductions, units, saved-array validation, source identity, owned-output cleanup and readable plot/table labels |
| WPHY01–WPHY14 | Real native HDF5 reads through the driver, independent physical-unit arrays, selection persistence, model comparisons, result tables, PNGs and disabled reruns |

Run the focused unit and integration checks from the workspace root:

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q \
  operatorbench/tests/test_physics_selection.py \
  operatorbench/tests/test_physical_grid.py \
  operatorbench/tests/test_flow_metrics.py \
  operatorbench/tests/test_acoustic_metrics.py \
  operatorbench/tests/test_physical_reports.py \
  operatorbench/tests/test_well_physics_driver.py \
  operatorbench/tests/test_seed_reports.py
```

The numerical oracles include density two over nine six-unit cells (mass 108),
velocity `(3,4)` at density two (kinetic energy 225 over nine unit cells),
linear shears with enstrophies 18 and 40.5, signed momentum and open-boundary
transport with unequal observation intervals. Acoustic checks use analytic
complex rotations, wrapped phases across the branch cut and independent
reference-amplitude-squared weights. Reporting distinguishes per-trajectory
seed averages from seed-level scalar means. Tests also verify that changing or
disabling a selection removes owned artifacts and preserves unrelated files.

The native driver checks mock model restoration and prediction, while retaining
actual HDF5 reading, physical calculations, arrays, JSON/CSV output and PNG
rendering. Existing driver regressions separately exercise real CPU fits for
both problems and multiple seeds. Tests use the temporary Python 3.12.16 CPU
environment described below. Production Well data, native GPU performance and
exact solver-level flux budgets are outside this validation. Boundary-row mass
flux is an explicitly approximate stored-frame diagnostic. Source coordinates,
cell sampling, gamma, cooling laws and masks must support any physical
interpretation; sanitized source arrays do not prove the original data were
finite on fluid cells. Acoustic spatial/boundary/flux residuals and cooling
energy budgets remain outside the implemented metric set.

The combined physical selection/numerical/reporting/driver suite passed
**150 tests and 78 subtests in 20.63 seconds**. The existing complete Well
driver and multi-seed checks passed **39 tests and 34 subtests in 181.31
seconds**, including actual fitted FNO/SNO/LSNO checkpoints. The generated
model-comparison regressions passed **22 tests in 25.88 seconds**. These are
focused runs for this change; the complete package suite was not repeated.
The driver CLI help and Python/JSON syntax checks also passed. Table and
dedicated metric figures were rendered and visually inspected for long labels.
After the final table layout adjustment, the reporting/seed regression passed
**54 tests and 22 subtests in 15.03 seconds**. PHYR32 verifies that all 108 cells
and labels in the many-metric comparison fit inside the canvas and clear the
title; its final completeness assertion also passed separately. These checks
cover 151 distinct physical/seed cases, plus the 39 driver and 22 generated
comparison cases above.

## Repeated Well seeds — 25 December 2026

The Well driver accepts `--seeds 17 29 43` and creates an independent campaign
for every selected dataset/seed pair. Model reports retain the ordered
`(trajectory, forecast_step)` error matrix; aggregation reads these small
matrices without repeating inference. Seed metrics and trajectory variation
have distinct definitions and explicitly named output columns.

| Test IDs | Scope |
| --- | --- |
| WSEED01–WSEED06 | Explicit/default seed configurations, validation before writes, partial-seed resume and exact requested-seed selection |
| WSEED07–WSEED12 | Six real checkpoints from two seeds and three models, different learned lifting weights, exact aggregate metrics/curves, plots, native byte preservation and seed ownership |
| SMET01–SMET04 | Independent scalar/curve/loss reductions, including a single seed with zero seed SD and nonzero trajectory SD |
| SMET05–SMET16 | Complete matching experiments, official identities, finite full-horizon matrices, epoch axes and protected output paths |
| SMET17 | Actual plotted centers and error-bar endpoints use trajectory SD rather than seed SD |
| SMET18–SMET19 | Aggregate destinations and symlinked output files cannot overwrite input model reports |
| SMET20–SMET21 | Empty seed selections and seeds outside the supported integer range are rejected independently |
| SMET22 | Error bars stop at zero while retaining the complete upper standard deviation |

Run the focused checks from the workspace root:

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q \
  operatorbench/tests/test_seed_reports.py \
  operatorbench/tests/test_well_seeds.py \
  operatorbench/tests/test_train_well_script.py
```

The independent error-matrix oracle has rollout means `[4, 5, 7.5]`, trajectory
SD after seed averaging `[1, 2, 3]`, and SD of seed-mean curves `[2, 1, 1.5]`.
Pooling seeds and trajectories would give different values. Renderer tests
check the actual percent-scaled lines and error-bar endpoints with deliberately
different seed SDs, including clipping a negative lower endpoint at zero.
The comparison figure contains only curves, markers, error bars and a legend;
the metric table remains a separate output. All standard deviations use `ddof=0`.

The driver and repeated-seed integration checks passed **39 tests and 34
subtests in 181.64 seconds**, including actual two-seed FNO/SNO/LSNO fits and
their six independently learned checkpoints. The aggregation checks passed
**22 tests and eight subtests in 9.04 seconds** after updating the comparison
curves to use error bars. Together these focused runs passed **61 tests and
42 subtests**, with no failures, skips or warnings. The
driver's `--help` and changed Python files also passed syntax checks.

The temporary CPU environment was rebuilt with Python 3.12.16, PyTorch
2.9.1+cpu, Lightning 2.6.6, neuraloperator 2.0.0, NumPy 2.5.5, Matplotlib 3.11.2,
h5py 3.16.0 and pytest 9.2.0. These checks use small synthetic native HDF5
collections. Production data, download completeness, native-resolution GPU
performance and multi-GPU seed campaigns remain outside this focused run.
The earlier complete-package results below predate this seed-only extension.

## Complete Well training/report driver — 24 December 2026

[train_well.py](../examples/train_well.py) creates independent FNO/SNO/LSNO
campaigns for both supported native collections, trains on sliding windows,
selects each model's best validation checkpoint and reports every official test
trajectory over its complete remaining horizon. Rectangular model grids and
static conditioning are now supported without resampling. Existing generated
square-grid experiments remain supported.

The focused [catalog](CASES.md#test_train_well_scriptpy) covers the driver and
the required native model/layer contracts:

| Test IDs | Scope |
| --- | --- |
| WRUN01–WRUN02 | Native fields/model channels and every shard's full stored length |
| WRUN03–WRUN04 | Every test identity and independent NumPy physical-unit full/per-step errors and final diagnostics |
| WRUN05–WRUN06 | Actual PNG/GIF/loss output and unchanged native input bytes |
| WRUN07–WRUN09 | Official membership, validation-best weights and train-only extrema |
| WRUN10 | Optional export of every full physical-unit forecast |
| WRUN11–WRUN14 | CLI configuration generation, validation before writes and resolved path separation |
| WRUN15–WRUN19 | Three distinct native model runs, identical-population comparison tables, matched PNG/GIF inputs, loss curves and temporary-cache cleanup |
| WRUN20–WRUN24 | Resume without refitting, changed-plan/report rejection, cache cleanup on failure and correctly named individual metric figures |
| WRUN25 | Actual radiative-layer scalar/vector training and full-test reports for all three models |
| WRUN26–WRUN27 | Partial two-dataset resume starts the unreached campaign; an empty resume fails before writes |
| RSH01–RSH15 | Rectangular shearlet coverage, per-axis transfer cutoffs, square equality, analytic multipliers/gradients and checkpoint metadata |
| NMOD01–NMOD19 | Rectangular conditioned models, stationary LSNO masks, dynamic residual/alignment, per-axis Gaussian smoothing and validation |
| NC01–NC09 | Native grid/static configuration, exact inspected layout and automatic campaign model derivation |

Run from the workspace root:

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q \
  operatorbench/tests/test_train_well_script.py \
  operatorbench/tests/test_rectangular_shearlets.py \
  operatorbench/tests/test_native_models.py \
  operatorbench/tests/test_native_comparison.py
```

The driver checks use actual one-epoch CPU fits on small synthetic native HDF5
files, complete official test forecasts, training and validation inspection,
rendered individual/comparison PNGs/GIFs, CSV/JSON reports and optional full
prediction exports. Independent NumPy calculations check all three models over
three Helmholtz forecast steps even though the training rollout is one step,
dynamic scales `[38, 76]`, equal trajectory weighting and population standard
deviations. The radiative task adds scalar pressure/density and two velocity
components on a native rectangular grid. CLI-only tests prepare both campaigns
without starting training. WB15 now verifies supported native static inputs
rather than the removed FNO-only rejection.

All **25 driver tests and 32 subtests passed in 107.14 seconds**, including real
three-model campaigns for both native problems. The SNO/LSNO/StreamWarp/new
native-model regression passed **111 tests and 52 subtests** in **6.25 seconds**,
with three CUDA-only skips; distributed CPU worker checks ran with local IPC
enabled. Seven experiment/campaign JSON examples parsed without loading data,
and the revised driver's `--help` passed. The remaining layer/config/campaign
regressions are included in the complete-suite result recorded below.

The complete Operatorbench regression passed **1,145 tests and 880 subtests**,
with **six CUDA-only skips**, in **469.14 seconds** with local IPC enabled.
The 64 warnings concern small test loaders/logging intervals, a deliberately
absent validation loader and the existing multithreaded-fork deprecation.
That run collected the first 23 driver cases. The final metric-label and
radiative-task cases passed in the 25-case run above; the final CLI class,
including WRUN26–WRUN27, passed **eight tests and two subtests in 3.93 seconds**.
Together these checks cover all 27 current driver cases and the complete
package behavior without rerunning unaffected training tests for the last CLI
and figure-label corrections.

The evaluation reduces final fields to scalar diagnostics immediately, rather
than retaining a population of spatial arrays. Only per-step error vectors and
small per-record report rows accumulate across trajectories. Only selected plot
forecasts are cached on disk, then removed on success or failure. Model reports
and comparison tables must have identical ordered records and saved source,
task and layout; unrelated older runs are excluded by explicit campaign paths.
Production Well downloads, upstream shard completeness, native GPU throughput
and multi-GPU Well execution are outside these checks. Dense native shearlet
banks and kernels require hardware profiling; small CPU fixtures establish
correctness rather than their production memory or runtime costs.

## Correctness and leakage audit — 24 December 2026

The [audit record](LEAKAGE.md) describes confirmed repairs, leakage boundaries
and remaining scientific limits. New checks LM26–LM29 reject negative LSNO
penalties while retaining zero. PT41 injects NaN/Inf backward gradients into
real transport pretraining and verifies that Adam never mutates parameters.
RA01 rejects completed-run reuse when its selected checkpoint is missing.
AE17 now prepares and replays the implemented forced-flow source; AE18 retains
rejection of an actually unknown recipe. Datum's KH01–KH03 checks independently
verify Fourier amplitudes, Nyquist derivatives, diffusion and source replay.

The complete Operatorbench suite passed **1,079 tests and 779 subtests**, with
**six CUDA-only skips**, in **407.05 seconds**. The complete Datum suite passed
**2,345 tests and 2,760 subtests**, with no skips, in **119.70 seconds**.
Both ran with local IPC enabled. Operatorbench emitted 64 warnings about small
test loaders/logging intervals, a deliberately absent validation loader and
forking from a multithreaded test process. No runtime or assertion failures
remain in either complete run.

Run both complete suites from the workspace root with local IPC enabled:

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q operatorbench/tests

PYTHONPATH=datum/src MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q datum/tests
```

Datum's notebook checks also require its optional `ipywidgets` dependency.
Existing Kelvin–Helmholtz preparations must be regenerated at a new artifact
path to use the corrected solver; stored numerical arrays are not rewritten.

## Sliding training windows — 24 December 2026

Joint training accepts `training.rollout_steps` and `training.window_stride`.
Windowing happens after trajectory membership is fixed. Validation and test keep
one initial-history forecast over their complete selected target interval.
An omitted rollout length keeps the previous one-window training behavior.
Normalization still fits the full selected training prefix once.

The focused checks are indexed in the catalog:

| Test IDs | Scope |
| --- | --- |
| SW01–SW23 | Complete starts and stride, tensor views, static inputs, bounded lazy read reuse, spawned workers, seeded ordering and exact rank coverage |
| EC53–EC58 | Canonical window settings, positive integer controls and horizon capacity in experiment/campaign configurations |
| TS07–TS11 | Eager/lazy Lightning forwarding, separate transport pretraining policy and pretraining rank-count preflight |
| WW01–WW11 | Actual FNO fit/test, physical full-forecast metrics, complete training scales, saved policy/resume, native file preservation, generated data and two-rank epoch control |

The complete package suite passed **1,073 tests and 775 subtests**, with
**six CUDA-only skips**, in **404.29 seconds**. All 45 new checks are included;
distributed CPU and loading-worker tests ran with local IPC enabled. The final
stride-30 assertion also passed a focused rerun. All seven shipped JSON examples
parse without loading or generating data. The environment is the Python 3.12.16,
CPU PyTorch 2.9.1 and Lightning 2.6.6 environment described below. The 63 warnings
concern small test loaders/logging intervals, a deliberately absent validation
loader and the existing use of fork from a multithreaded test process.

For 100 frames, history 10, rollout 10 and stride one, the independent expected
count is 81 training windows. Tests inspect both final-start values and optimizer
updates. File-backed reader logs check reuse across batches in a real spawned
worker. The two-rank check records actual consumed windows, sampler epochs and
optimizer counts over two epochs, including partial batches. Synthetic native
Well files retain their official memberships, static masks and raw bytes.

Run the focused checks with local IPC enabled:

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q operatorbench/tests/test_windows.py \
  operatorbench/tests/test_window_workflow.py \
  operatorbench/tests/test_experiment_config.py \
  operatorbench/tests/test_training_sources.py
```

The one-trajectory cache stores adapted dynamic/static tensors per lazy training
worker, rather than expanded windows or open HDF5 handles. Source files must
remain immutable. Multiple workers or ranks can each read the same trajectory;
the checks do not claim one global read per epoch. Full source trajectories are
still read before field/frame selection. GPU throughput and production Well
collections are not benchmarked. More windows increase optimizer work per epoch.
Existing input configurations remain valid for fresh runs; saved runs from
before the canonical window settings were added require a new run.

## Domain packages — 24 December 2026

Code now lives in `data`, `models`, `layers`, `training`, `inference`,
`experiments` and `visualization`. The root command modules parse arguments and
dispatch to services. [ARCHITECTURE.md](../ARCHITECTURE.md) records the module
responsibilities and current Python entry points.

The refactor preserves existing experiment configurations and saved data/run
schemas. Runner execution is split into runtime coordination, data replay,
stage-model/checkpoint setup, worker execution, single-model execution, campaigns
and inspection. Rollout execution is separated from objectives. Both evaluation
workflows share forecast statistics, saved-model discovery and model labels;
visualization receives arrays or statistics for rendering. Duplicate file-hash
and floating-tensor validation implementations use shared functions.

Existing tests now import and patch their actual owning modules. Progress tests
check emitted scaling messages instead of relying on one module holding every
logging function. MC22 checks identical deterministic labels for repeated model
types. All existing test IDs and numerical expectations are retained.

The full regression run passed **1,026 tests and 749 subtests**, with
**six CUDA-only skips**, in 391.90 seconds. Two additional failures were stale
mock paths in `test_training_sources.py`; after correcting those paths, all six
tests in that file passed. **All 1,028 distinct executable tests therefore
passed across the full run and focused rerun.** The full suite was not repeated
after that test-only correction. Distributed CPU and multiprocessing checks
ran with local IPC enabled. The suite emitted 61 warnings about small Lightning
test loaders/logging intervals and the existing use of fork from a
multithreaded test process.

Earlier focused validation passed **190 training/loss/normalization tests and
132 subtests**, with **one CUDA-only skip**. All **37 evaluation checks** and
**22 worker-progress and output-path checks** passed. The three CLI modules
also passed their `--help` invocation checks. These focused counts overlap the
full suite.

The temporary environment was rebuilt with Python 3.12.16, CPU PyTorch 2.9.1,
Lightning 2.6.6, NumPy 2.3.5, h5py 3.16.0, neuraloperator 2.0.0 and
Matplotlib 3.11.2. Run the package suite with local IPC enabled:

```sh
PYTHONPATH=operatorbench/src:datum/src:operatorbench/tests \
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/operatorbench-test-mpl \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m pytest -q operatorbench/tests
```

These CPU checks use synthetic Well fixtures. Production collection and GPU
throughput validation remain outside this reorganization.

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

These tests used small synthetic HDF5 files, not downloaded production Well
collections. They did not measure GPU throughput, eight-GPU execution or model
boundary suitability, and did not exercise Well transport pretraining. The reader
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
