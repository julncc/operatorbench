# Operatorbench

Operatorbench provides neural-operator models and training using Datum data.
The standard FNO baseline, SNO,
LSNO, metrics, generated and Well data loading, transport pretraining and Lightning
joint-rollout training, unified configuration and a single-node-per-case
experiment runner are implemented.

## Code organization

| Package | Responsibility |
| --- | --- |
| `data/` | Source/task declarations, containers, record adaptation, batching and field normalization |
| `models/`, `layers/` | Model construction, numerical architectures and their reusable layers |
| `training/` | Autoregressive execution, objectives, metrics and Lightning stages |
| `inference/` | Physical-unit forecasts, saved checkpoint discovery and forecast statistics |
| `experiments/` | Configuration, saved artifacts, worker execution, campaign scheduling and inspection |
| `visualization/` | Rendering, including run plots and independent-evaluation plots |
| `runner`, `evaluation`, `comparison` | Command-line argument parsing and dispatch |
| `utils` | Strict JSON reading, streaming file hashes and shared tensor validation |

The [architecture guide](ARCHITECTURE.md) lists the modules and their dependency
direction. `experiments.execution` runs one model; `experiments.comparisons`
schedules cases, folds and models. Worker setup and saved-run inspection have
their own modules. Rendering receives arrays or statistics and does not select
models or source membership. Models are loaded one at a time for comparisons.
Experiment configuration and saved-run schemas are unchanged by this
reorganization. Python imports use the current package paths shown below.

## Run the experiments

The [all-experiments configuration](examples/all_experiments.json) contains
15 generated problem cases. Each case trains LSNO, SNO and FNO on all five
folds by default. Run every case, in configuration order, with:

```sh
MPLBACKEND=Agg python -m operatorbench.runner operatorbench/examples/all_experiments.json
```

The cases run sequentially on the allocated node. To distribute them across a
SLURM array, use indices `0-14` and pass `"$SLURM_ARRAY_TASK_ID"` as the final
argument. Each job then runs one case and all its selected folds. The case
order is:

| Index | Case |
| --- | --- |
| 0 | turbulence |
| 1 | navier_stokes |
| 2 | euler_vortex_patches |
| 3 | burgers_inviscid |
| 4 | burgers_viscous |
| 5 | polygonal_shocks |
| 6 | spiral_shocks |
| 7 | sheared_stripes |
| 8 | diffusion_isotropic |
| 9 | diffusion_anisotropic |
| 10 | wave_isotropic |
| 11 | wave_anisotropic |
| 12 | advection_fourier |
| 13 | advection_bent_ridge |
| 14 | advection_anisotropic_ridge |

All 15 cases save 50 observations at 128×128, spaced 0.05 time units apart.
Cases 8–12 group several parameter values for each initial condition. Case 8
has 1,280 trajectories. Cases 9–12 each have 1,278 so the last initial field
has a complete set of parameter values. The other cases have 1,280
single-trajectory groups (768 training, 256 validation and 256 test per fold).
Both wave cases use `pulse_packet_mixture` with independently sampled initial
displacement and velocity fields, a shared seed of 31 and Fourier radius 6.
The float32 trajectory values occupy about 66.4 GiB in total;
check available storage and host memory before launching the full array.
This campaign contains generated cases. The separate Well example declares
external sources with their official splits.

Edit `data.cases[i].source.parameters` to choose the resolution for that case.
`N` is the model's data grid and `solver_N` is Datum's numerical grid.
For example, a vortex-patch case can use the following parameters:

```json
{"N": 128, "solver_N": 512, "T": 50, "dt": 0.01, "stride": 5, "max_step": 0.005}
```

The 15-case template uses 512² for energy-spectrum turbulence, Euler vortex
patches and all four Burgers cases, 256² for the two translated ridges, and
native 128² for the smooth Fourier Navier–Stokes and remaining linear cases.
For these generators, omitting `solver_N` selects the native grid, and an
explicit solver grid must be an integer multiple of `N`. Model dimensions
are inferred from the saved fields. When changing a source declaration for a
prepared case, select a fresh `artifact_path` to keep both data versions.

The campaign selects `"training": {"loss": "mse", ...}`. Set `loss` to
`"relative_l2"` to use the relative objective instead. The choice applies to
both transport pretraining and joint training. This campaign runs 150 joint
epochs with transport pretraining disabled. LSNO's configured alignment
and velocity terms remain active; validation and checkpoint selection still
use full-rollout relative L2. The `history-10-mse-maxabs` run name separates this
diagnostic from earlier runs while allowing the same saved data to be reused.

Each case sets its own `artifact_path`, resolved relative to the configuration
file. Generated preparations and run outputs live there. Well cases use a
separate `source.data_path` for the downloaded collection. Set these paths to
absolute locations to use another filesystem. The full array trains 15 cases × 5 folds × 3 models, or
225 model runs.

Raw Well HDF5 files are opened read-only. Metrics, predictions, plots, GIFs,
checkpoints, logs and temporary report/configuration files stay in the declared
output tree. Training, resume and report entry points check existing destinations
before writing. Symbolic links, including dangling links and links within the
output tree, and multiply linked files are rejected. These checks also protect
individual files inside nested folders. Report files are published by atomic
replacement. Use ordinary directories and independent files for experiment
outputs; raw source and output trees must not overlap.

For a single-case example, run:

```sh
MPLBACKEND=Agg python -m operatorbench.runner operatorbench/examples/all_experiments.json 14
```

The optional final argument is the **zero-based index** into `data.cases`;
without it the runner processes every case. The selected case is recorded in
each saved configuration. The runner generates the Datum preparation if needed, then
trains the selected models for each selected fold. The default order is LSNO,
SNO, FNO, on each fold in that case's `folds`. After all configured models finish a
fold, the runner makes that fold's multi-model comparison before starting the
next fold. LSNO uses transport pretraining when enabled.
Progress messages identify the problem, fold and model, along with data
generation or loading, checkpoints, training, testing and plot destinations.
Fresh starts and resumes without checkpoints state whether training starts from
scratch or uses pretrained transport weights.
The example requests eight GPUs, 52 generation workers (`data.workers`) and
four loading workers (`execution.workers`) per training process. On eight GPUs,
that means 32 loading workers. Generation and training are separate stages.
Batch size is per GPU or CPU worker. Joint training pads an uneven window count
by repeating the seeded order's first windows. Validation and test pad execution
to equal rank lengths and exclude those repeats from metric sums and counts.
Official split membership stays unchanged. Without an explicit training
rollout length, each training trajectory supplies one window.

For a SLURM job array, pass the array index to run one case per job. For
example, for two cases with one node and eight GPUs allocated to each job:

```sh
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=8

python -m operatorbench.runner experiment.json "$SLURM_ARRAY_TASK_ID"
```

Set the array bounds to the zero-based case indices and adjust the GPU
allocation to the cluster. SLURM schedules each job independently and may
place jobs on the same physical node unless the allocation prevents it. Each
job must see its allocated GPUs. Each case uses one node and Lightning creates its
local workers; distributing one model over several nodes is not implemented.
The shared filesystem must support advisory file locks. Coordinators lock the
preparation's parent directory during generation and validation, without creating
a sibling lock file. Sibling preparations serialize during that phase; their
training stages remain independent. Run locks prevent simultaneous updates. Run
directories and results are not silently overwritten.

For multiple devices, the runner gives Lightning an explicit local
`LightningEnvironment`. Inherited SLURM task counts therefore do not become
Lightning worker counts. Scheduler variables, `CUDA_VISIBLE_DEVICES`, NCCL,
Gloo and thread settings are retained. Each stage starts a fresh local
rendezvous; inherited `MASTER_ADDR`, `MASTER_PORT`, `NODE_RANK`, `GROUP_RANK`
and `LOCAL_WORLD_SIZE` are cleared from its worker environment. In single-device
`auto` mode, `SLURM_NTASKS` and `SLURM_PROCID` are also cleared from that
worker environment to avoid automatic SLURM detection and rank-zero filtering.
The coordinator's environment is unchanged.
Externally launched `torchrun` ranks are not supported by this runner: launch
one coordinator per case and let Lightning start its local workers.

An explicit GPU request checks CUDA availability and the number of visible
devices before generating data. With `accelerator: "gpu"`, unavailable GPUs
raise an error rather than falling back to CPU. The GPU count is relative to
the job's `CUDA_VISIBLE_DEVICES` setting.

For one SLURM step with one task per node, each task can instead pass
`"$SLURM_PROCID"` as its case index.

Each model run saves `last.ckpt` and the best checkpoint by validation
full-rollout relative L2. The comparison tests and plots each model's best
checkpoint and saves test metrics in its `result.json`. Pass `--resume` to
continue an interrupted comparison with the same settings and saved data.
Completed models are verified and reused; an unfinished model resumes from its
latest available checkpoint. Without a case index, resume also starts cases
that the campaign had not reached, using its recorded source revisions. The
runner requires the same canonical configuration on resume. It checks saved
settings, source/task declarations, exact role membership and layout before
reusing a run. Generated preparation metadata are also checked; each trajectory
is validated when loaded.
Optional `--datum-revision` and `--operatorbench-revision` arguments record
explicit source revisions; omitted revisions remain unknown.

Joint training uses no joint checkpoint for a new run. With `--resume`, it
checks only that model and fold's `checkpoints/last.ckpt`; if absent, joint
training starts without a joint checkpoint. Transport pretraining uses only
the same run's `pretraining/checkpoints/last.ckpt`. Evaluation uses the
selected checkpoint in the same run. Managed runs require ordinary, independently
stored checkpoint files in the appropriate stage's checkpoint directory. The
worker logs the selected resume paths. A checkpoint copied into that directory
cannot be identified as belonging to a different run from its path alone.

Training and pretraining metrics are saved as CSV files in each stage's
`metrics/` folder. Each trained model also saves `plots/loss.png`: one panel
compares train and validation prediction losses per step, and another shows
validation full-rollout relative L2. This comparison workflow saves scalar test
metrics; the Well driver below adds complete per-trajectory and per-step reports.
Enabled transport pretraining also saves `plots/pretraining.png`, with separate
panels for total objective, one-step prediction loss and the already-weighted
velocity penalty. It is written after pretraining completes, before joint
training starts, and regenerated when plotting a saved run. Pretraining and joint
training retain separate epoch axes and independently replace resumed log tails.
Eight-GPU and multi-node SLURM execution have not been tested here.

For generated data, each local worker loads all three roles into host memory. For 1,280
single-channel trajectories of 50 frames at 128×128, the field arrays alone
take about 3.9 GiB per worker, or about 31 GiB for eight workers, before
loading and model overhead. Make sure each job has sufficient host memory.

### Targeted parameter sweeps (cases 8–12)

From the directory containing the `datum/` and `operatorbench/` checkouts:

```sh
mkdir -p logs
sbatch operatorbench/examples/datum_toys.sbatch
```

The batch script requests resources and starts the container. The Python driver
`operatorbench.datum_toys` runs one case, including its fold loop, parameter
sweep when configured, and report checks. To exercise the same driver directly
in an environment with both packages installed, for example on case 10:

```sh
python -m operatorbench.datum_toys operatorbench/examples/all_experiments.json 10 --smoke --fold0-only
```

The default array runs the main comparison on all ten selected toy cases
(0, 2–4 and 7–12), with up to five case jobs running concurrently.
Cases 8–12 also run a parameter sweep using their checkpoints. Each case
trains FNO, SNO and LSNO once per fold for 1,000 epochs. The five group folds
give 150 fits across ten cases. A batch of eight per GPU across eight GPUs
gives 12 or 13 optimizer updates per epoch, depending on fold size.
Each model sees ten state frames and predicts forty. Wave frames contain
both displacement and velocity. The
physical coefficients are saved in trajectory provenance and withheld from
model inputs. Every variant of an initial condition belongs to the same split.

Each case shares one prepared dataset across folds. Fold 0 completes its
training, held-out reports and independent evaluations before fold 1 starts.
To prioritize fold 0 across all ten cases, submit
`sbatch operatorbench/examples/datum_toys.sbatch --fold0-only`. Once that array finishes, run
`sbatch operatorbench/examples/datum_toys.sbatch --resume` to reuse its checkpoints and complete
folds 1–4.

To check the cluster image and report generation before a production run:

```sh
mkdir -p logs
sbatch --gres=gpu:1 --cpus-per-task=2 operatorbench/examples/datum_toys.sbatch --smoke
```

This one-epoch run uses the same ten cases, all three model types and every
configured sweep point. It uses smaller networks and 16×16 fields with two
history and two forecast frames. It scores two independent initial conditions
per setting and writes the metrics, plots, GIFs and comparisons under
`cv5-smoke-1e/`. Add `--fold0-only` for a single-fold smoke test.
The 1,000-epoch submission writes under `cv5-1000e/`.

To check distributed training and checkpoint evaluation in the cluster image,
request two GPUs and select two devices in the smoke profile. Case 7 exercises
all three models on one fold without a parameter sweep.

```sh
sbatch --array=7 --gres=gpu:2 --cpus-per-task=4 operatorbench/examples/datum_toys.sbatch --smoke --smoke-devices 2 --fold0-only
```

This writes to `cv5-smoke-1e-2devices/`. On CPU with PyTorch 2.7 and Gloo,
DDP failed while synchronizing LSNO's complex Fourier weights. A single-device
smoke run does not exercise this step. GPU/NCCL behavior requires a cluster run.

| Case | Physical quantity | Training values | Held-out interpolation | Held-out extrapolation |
| --- | --- | --- | --- | --- |
| 8 · isotropic diffusion | Scalar κ, with tensor κI | 0.0025, 0.005, 0.01, 0.02, 0.04 | Four adjacent geometric midpoints | 0.00125, 0.08 |
| 9 · anisotropic diffusion | Principal-axis angle, trace 0.02, eigenvalue ratio 8 | 0° to 150° every 30° | 15° to 165° every 30° | — |
| 10 · isotropic wave | Wave speed c, with squared-speed tensor c²I | 0.5, 1, 1.5 | 0.75, 1.25 | 0.25, 1.75 |
| 11 · anisotropic wave | Principal-axis angle, squared-speed trace 2, eigenvalue ratio 8 | 0° to 150° every 30° | 15° to 165° every 30° | — |
| 12 · Fourier advection | Speed multiplier a, velocity a(1, 0.7) | 0.5, 1, 1.5 | 0.75, 1.25 | 0.25, 1.75 |

Edit the training lists in `data.cases[i].source.parameters`: `diffusivities`,
`principal_angles_degrees`, `wave_speeds`, or `speed_multipliers`.
Population sizes give 256 initial conditions at five diffusivities, 213 at six
orientations, and 426 at three speeds. For a custom population, choose a
multiple of the number of training values to keep complete groups. Both
orientation tests cover the full 180° period; 165° lies between 150° and 0°.
Speed tests use arithmetic midpoints and extend half the adjacent training
spacing on each side, with a positive lower bound.

For each fold, evaluation reuses its three checkpoints at every seen and
held-out value. All folds use the same 16 new initial conditions (seed 32). For
waves this pairs both initial fields. All 16 count toward the metrics. The
job renders a matched trajectory and comparison GIFs at every value and
retains the standard held-out fold reports.

Per-fold evaluation outputs are under
`operatorbench/runs/datum-toys/<case artifact folder>/cv5-1000e/independent/fold-<i>/`.
The per-value folders contain `per_trajectory.csv`, per-step metrics and field
plots. The top-level `by_<parameter>.csv` and `relative_l2_by_<parameter>.png`
compare full-rollout relative L2 across the sweep. Pointwise 95% intervals
use the same 2,000 bootstrap draws of initial conditions across values and
models (seed 0).

After all five folds finish, `cross_validation/held_out_folds.csv` and
`cross_validation/independent_folds.csv` in the case's `cv5-1000e/` folder
report each fold's full-rollout relative L2, the mean, and the sample
standard deviation across the five folds. The held-out CSV also weights the
five means by their test trajectory counts for an overall out-of-fold mean.
On the shared independent test bank, the fold standard deviation describes
how the fitted models vary across training splits.

To test another value on saved checkpoints, run the independent evaluator with
one of `--diffusivity`, `--principal-angle-degrees`, `--wave-speed`, or
`--speed-multiplier` for the corresponding case. For example:

```sh
python -m operatorbench.evaluation operatorbench/runs/datum-toys/advection_fourier-speeds/cv5-1000e 0 \
  --speed-multiplier 1.1 --grid-size 128 --steps 40 --seed 32 --count 16 \
  --plot-count 1 --device cuda --output advection-speed-1.1
```

## Run with The Well

Install Datum's HDF5 extra and Operatorbench's training/visualization extras:

```sh
python -m pip install -e './datum[hdf5]' -e './operatorbench[training,visualization]'
```

For independent training and complete test reports for both datasets, run
[train_well.py](examples/train_well.py) from the workspace root on your server:

```sh
MPLBACKEND=Agg python operatorbench/examples/train_well.py \
  --data-root /path/to/the_well \
  --output-root /path/to/experiments/well \
  --seeds 17 29 43 \
  --history 10 --rollout-steps 10 --window-stride 1 \
  --epochs 100 --batch-size 1
```

This command runs training, complete-test evaluation, plots/GIFs and seed
aggregation in sequence. Physical diagnostics are enabled by default. No
separate metrics or plotting command is required. Progress messages identify
each dataset/seed campaign, model evaluation and final seed aggregation.

The data root must contain `turbulent_radiative_layer_2D/data/{train,valid,test}`
and `helmholtz_staircase/data/{train,valid,test}`. The script trains FNO, SNO and
LSNO separately for each dataset and requested seed, with independent weights,
train-only max-absolute scales and outputs. The default seeds are `17 29 43`;
`--seeds` accepts any nonempty list of distinct integers from 0 to 4294967295.
Use `--seeds 17` for one trial. All trials use the same official assignments,
with no cross-validation. Pretraining is disabled by default; add
`--pretrain-epochs 10` to fit LSNO's transport for ten one-step epochs before
joint training. FNO and SNO train directly. Each model selects the checkpoint with
the best validation full-rollout relative L2.
All three Helmholtz models receive the stationary mask as an additional input.
Native rectangular grids are preserved without cropping, padding or resampling.
LSNO uses the mask to condition transport and correction, while transporting
only dynamic fields and leaving the mask stationary.

All stored frames are used. The script checks time-axis lengths in every local
train, validation and test shard and rejects differing lengths rather than
silently choosing a shorter prefix. Training uses sliding windows; validation
and test each forecast every remaining frame from the initial history. Every
locally indexed official test trajectory contributes to evaluation. This does
not verify that your download contains every shard in the upstream release.

Defaults use one GPU, zero loading workers and activation checkpointing during
rollout training. Adjust `--batch-size`, `--devices` and `--workers` for the
server after measuring memory and I/O. Uneven populations are supported across
multiple devices, including splits smaller than the device count. Native Well
readers support fork, spawn and forkserver loading workers. Spawn/forkserver
entry points require the usual `if __name__ == "__main__"` guard.
Use `--accelerator cpu` for a small CPU check.
SNO and LSNO retain their existing dense shearlet multipliers. Native high
resolutions can require substantial memory and computation even with batch one;
the small CPU correctness checks do not establish native GPU throughput or VRAM
requirements. Models are trained and reported sequentially so their GPU
allocations do not accumulate across models.

To compare loading workers and batch sizes on the server, point
[benchmark_well_training.py](examples/benchmark_well_training.py) at one saved
model run containing `config.json`, `data.json` and, when enabled,
`normalization.json`:

```sh
python operatorbench/examples/benchmark_well_training.py \
  --run-dir /path/to/saved/model-run \
  --output-dir /path/to/benchmarks/well-throughput \
  --devices 8 --warmup 20 --steps 200
```

This runs workers/batch-per-GPU pairs `4:8`, `1:8` and `1:16` in separate
processes with the same model, seed, official membership, saved scales, rollout
and activation-checkpointing settings. It starts fresh joint-training weights;
it does not restore a checkpoint or run transport pretraining. All trials use
spawn and persistent loading workers, keeping the saved prefetch and pinning
settings. Only disposable training updates run: validation, checkpoints and
plots are disabled. The source collection and saved run are read only; use a
new output directory outside both.

`summary.json` reports processed windows per second using actual batch sizes
and the slowest rank's elapsed time. Each trial also saves `settings.json`,
`rank-N.json` and `rank-N.csv`: per-batch loader wait, host transfer/update
timing, CUDA transfer/update stream elapsed time, scheduled trajectory changes,
and peak allocated/reserved CUDA memory. Each rank has mean, median, p95 and
maximum latency statistics. Warmup and setup are excluded. CUDA events are
drained at measurement boundaries without adding per-step synchronization.
Loader wait can overlap GPU work; device update elapsed includes launch gaps
and distributed dependencies, so these intervals cannot be added together or
interpreted as isolated communication time. CPU runs record device timings and
CUDA memory as null.

Use `--trials 4:8 1:8 1:16` to select pairs and `--repeats 3` to rotate their
order across repeated comparisons. OS file caches are not flushed. Increase
`--steps` if the script reports fewer than three distinct measured trajectories
on a rank. Throughput includes repeated training windows used for DDP padding;
changing batch size also changes optimization, so these runs do not compare
prediction quality. A failed trial stops the sweep and preserves completed
reports. CPU/HDF5 and two-rank Gloo checks validate execution; native CUDA/NCCL
throughput must be measured on the target server.

Use `--dataset turbulent_radiative_layer_2D` or `--dataset helmholtz_staircase`
to launch separate jobs. Use `--write-configs-only` to inspect the generated
configurations without training, and repeat the same command with `--resume`
to continue saved campaigns and start a dataset/seed pair the earlier invocation
had not reached. Resume requires at least one selected campaign to exist. Existing
configurations must match; choose a new
output root when changing experiment settings. The output root must be outside
both raw collections.

Each trial saves its configuration under `OUTPUT/configs/DATASET/seed-SEED.json`.
Model runs live under
`OUTPUT/DATASET/seed-SEED/runs/well-history-H-rollout-R-stride-S-MODEL-fold-0/`,
where `MODEL` is `fno`, `sno` or `lsno`:

| Output | Contents |
| --- | --- |
| `result.json`, `normalization.json`, `data.json`, `checkpoints/` | Runner metrics, training scales, exact official membership and learned weights |
| `plots/` | Joint loss curves, optional `pretraining.png` diagnostics and one forecast example per development role |
| `evaluation/metrics.json` | Population means and standard deviations of full-rollout relative L2, L1/L2 norms, per-step relative L2 and final-frame diagnostics |
| `evaluation/per_trajectory.csv` | Record/group IDs and full-rollout relative L2, L1 and L2 for every test trajectory |
| `evaluation/per_step.csv`, `evaluation/metrics.png` | Error curve across the complete forecast horizon and final-frame summary |
| `evaluation/per_trajectory_step_errors.npy` | Float64 relative-L2 matrix with axes `(test_trajectory, forecast_step)`, in the CSV's record order |
| `evaluation/plots/` | Reference, prediction and signed-error PNGs/GIFs for the first three test trajectories, separately for each dynamic channel |

The corresponding campaign directory,
`OUTPUT/DATASET/seed-SEED/comparisons/well-history-H-rollout-R-stride-S/evaluation/`,
contains combined `metrics.json`, `per_trajectory.csv`, `per_step.csv` and
`metrics.png` for all three models. `loss.png` and `loss_curves.csv` compare
training loss, validation loss and validation full-rollout relative L2.
When LSNO pretraining is enabled, `pretraining.png` compares its three transport
diagnostics, and `loss_curves.csv` includes their `pretrain/` rows on the
pretraining epoch axis. Models without that stage contribute no pretraining rows.
Its `plots/` contains matched reference/FNO/SNO/LSNO prediction and error PNGs
and GIFs for the same selected test trajectories and channels. Exact saved
source, task, ordered test membership and channel layout must agree before
models are compared; unrelated runs are never discovered by folder scanning.

After all requested seeds for a dataset finish, `OUTPUT/DATASET/evaluation/`
contains the seed-averaged reports:

| Output | Contents |
| --- | --- |
| `metrics.json`, `metrics.csv` | Each model's test metrics, mean and population standard deviation across seed-level test means |
| `per_seed_metrics.csv` | The underlying scalar value for every explicit seed/model pair |
| `per_step.csv` | Mean rollout error, trajectory standard deviation and seed standard deviation in separate columns |
| `rollout.png`, `fno-rollout.png`, `sno-rollout.png`, `lsno-rollout.png` | Combined and individual error curves with markers and trajectory mean ± standard deviation error bars; lower bars stop at zero |
| `metrics.png` | Model comparison table with mean ± standard deviation across seeds |
| `loss.png`, `loss_curves.csv` | Training/validation comparisons averaged over seeds, with seed standard deviation |
| `pretraining.png` | Enabled LSNO pretraining diagnostics, mean ± population standard deviation across seeds; numerical curves are included in `loss_curves.csv` |
| `MODEL-per_trajectory_step_errors_mean.npy` | Each test trajectory's error curve averaged across seeds |

The two sources of variation are kept separate. For scalar metrics, first
average the complete test population within each seed, then take the mean and
standard deviation across those seed averages. For rollout errors
`e[seed, trajectory, step]`, first average each trajectory over seeds. The
plotted curves and error bars are the mean and standard deviation over test
trajectories. Error bars appear at sampled steps, including the final step;
the curves include every forecast step. Their lower bounds are clipped at zero.
`per_step.csv` separately records the standard
deviation across seeds' test-mean curves. Seeds and trajectories are never
pooled as independent samples. All standard deviations use `ddof=0`; one seed
has zero seed standard deviation while trajectory variation can remain nonzero.
CSV/JSON relative errors are ratios; curve axes display percentages.

Aggregation reads saved error matrices and scalar reports, without another
model inference pass. All requested seeds must have the same source snapshot,
ordered official membership, full horizon, model/training settings and epoch
axes. Only seed and artifact locations may vary. Other seeds or older runs in
the output folder never enter the result. Field images and GIFs remain examples
of individual trajectories within each seed; fields from unrelated trajectories
are not spatially averaged.

### Select physical diagnostics

The server driver also computes physical diagnostics during its existing test
forecast pass. Training, normalization and validation checkpoint selection do
not use these diagnostics. The defaults are the selections in
[well_physics.json](examples/well_physics.json). To choose quantities, copy that
file, edit each dataset's `metrics` list, and run:

```sh
MPLBACKEND=Agg python operatorbench/examples/train_well.py \
  --data-root /path/to/the_well --output-root /path/to/experiments/well \
  --seeds 17 29 43 --physics-config operatorbench/examples/well_physics.json
```

An empty list disables that dataset's physical diagnostics. An omitted dataset
in an explicit file is also disabled. `--no-physics` disables both profiles;
ordinary forecast errors remain available. The resolved selections are saved
in `OUTPUT/configs/physical-metrics.json` and reused when no new selection is
provided. Repeat the command with `--resume` to reuse existing trained models
and recompute reports with a changed selection. Direct Python calls to
`run_dataset` or `evaluate_test` enable physical diagnostics through their
`physical_metrics` argument; its default `None` computes ordinary errors only.

Radiative-layer selections:

| Name | Definition |
| --- | --- |
| `mass` | Area integral of density |
| `mass_balance` | Signed mass change since the last observed frame plus trapezoid-integrated outward boundary mass flux; compare with the same stored-frame estimate for the reference |
| `momentum` | Separate area integrals of density times x/y velocity |
| `kinetic_energy` | Half the area integral of density times squared speed |
| `enstrophy` | Half the area integral of squared scalar vorticity |
| `vorticity` | Vorticity RMS and spatial RMSE of the predicted vorticity field |
| `positivity` | Separate nonpositive density/pressure area fractions |
| `turbulent_rms` | Density-weighted velocity RMS after subtracting each y row's density-weighted mean along periodic x |
| `temperature` | Mass-weighted native pressure/density temperature proxy |
| `cold_mass_fraction` | Mass fraction below the explicit `options.cold_temperature` proxy threshold |
| `temperature_histogram` | Mass fractions for explicit `options.temperature_bins`, including underflow and overflow |
| `internal_energy`, `total_energy` | Pressure integral divided by explicit `options.gamma - 1`; total energy additionally includes kinetic energy |

The default flow profile selects the first seven entries. Temperature, cold
fractions, histograms and thermal energies require positive density and
pressure. Turbulent RMS requires positive density. Requested undefined
quantities raise a useful error; negative predictions are never silently
clipped. The positivity diagnostic remains available for such predictions.
Cold thresholds and bin edges must be declared in native pressure/density
units, and `gamma` must be finite and greater than one. No thresholds are fitted
to test data. Source parameters must be chosen for the physical experiment;
the code does not infer an equation of state or cooling/heating prescription.

Acoustic selections:

| Name | Definition |
| --- | --- |
| `amplitude` | Fluid pressure-amplitude RMS and spatial RMS amplitude error |
| `phase` | Wrapped phase RMS error, weighted by reference amplitude squared and cell area |
| `harmonic` | Residual of the analytic complex phase rotation, using each trajectory's actual time intervals and the last observed frame; normalized by that observed frame's fluid RMS pressure |
| `pressure_power` | Fluid area integral of squared complex-pressure amplitude; an amplitude proxy |

All four acoustic entries are enabled by default. The stationary binary mask
uses fluid value one unless `options.fluid_mask_value` explicitly selects zero.
`options.phase_amplitude_floor` defaults to zero in native pressure units;
support depends only on reference amplitude above that fixed threshold. Empty
phase support or zero predicted amplitude on that support is undefined and
raises. `harmonic` reads the trajectory's constant `omega` scalar, or an explicit
positive `options.omega` override. Missing frequency metadata raises rather than
guessing a period. Physical units absent from source metadata stay native units.

Every model's `evaluation/physical_metrics.npz` stores float64 arrays with axes
`(prediction/reference/error, test_trajectory, forecast_step)`, one named array
per diagnostic. Its JSON report records the selection, units, observable and
error curves, trajectory standard deviations, final-step error and the mean
error over the complete forecast. Most observable errors are absolute scalar
differences; vorticity and acoustic amplitude retain spatial field errors.
Phase and harmonic diagnostics use their explicitly defined RMS errors.

Dedicated `evaluation/physics/METRIC.png` figures compare observable curves
with the reference and show prediction-error curves separately. These are
produced for each model, each seed's model comparison and the aggregate seed
comparison. Their error bars describe test trajectories, after per-trajectory
seed averaging for aggregate plots. A manifest records owned plots, so changing
the selection removes obsolete generated physical plots while retaining
unrelated files. Numerical and physical errors share `metrics.csv` and the
result-table figures. Tables report final-step physical errors; aggregate
tables and CSVs additionally include rollout-mean physical errors with mean
and standard deviation across seed-level test means. The aggregate directory
also contains `MODEL-physical_metrics.npz` with per-trajectory seed averages.

Spatial integrals use full uniform Cartesian cell weights `abs(dx * dy)` with
ascending or descending coordinates. Vorticity uses centered periodic x
differences and nonperiodic y differences, with one-sided boundary stencils.
These diagnostics do not impose periodicity on y. Mass balance estimates face
fluxes from stored boundary rows and integrates over stored observation times;
it is an approximate balance, not the solver's exact discrete budget. Both
prediction and reference estimates are retained. No metric assumes constant
mass in an open domain, conserved enstrophy in compressible flow, or constant
energy in a cooling system. Cooling-energy budgets and acoustic spatial,
boundary and flux residuals are not implemented until their source and geometry
requirements are established. The existing generic mean-square diagnostic
remains a numerical field statistic rather than being relabeled physical energy.

Metrics use predictions restored to physical units and the complete spatial
grid, including masked locations, for ordinary forecast errors. The physical
acoustic diagnostics above use the fluid mask. Relative L2 divides the flattened error norm
by the reference norm. L1 and L2 are full-forecast norms, not MAE or RMSE.
Within-seed summaries weight trajectories equally, with population standard
deviations. Final-frame mean squared field and peak/reference-peak ratios are
descriptive diagnostics, not conservation laws. Each trajectory's peak ratio
averages only channels with a nonzero reference peak. Zero reference channels
remain included in mean square and all forecast errors. An entirely zero
reference frame has no defined peak ratio.

Each model report makes a second complete test pass after the runner's scalar
test evaluation, processing one trajectory at a time. `--plot-count N` limits test
field rendering only; `--plot-count 0` still evaluates every test trajectory.
`--gif-stride N` controls animation sampling. Add `--save-predictions` to save
every full physical-unit forecast as `evaluation/predictions/trajectory-NNNN.npy`
with axes `(forecast_step, x, y, channel)`; the test index is mapped to its record
ID in `per_trajectory.csv`. Forecast arrays are not exported by default.
Only the selected comparison forecasts are cached temporarily inside the output tree and
removed after reporting, including on report failure. Comparison rendering
reuses these predictions rather than running a third inference pass.
Explicit report reruns replace matching files; use a fresh output root to avoid
retaining extra figures or prediction files from earlier rendering options.

[well.json](examples/well.json) contains the two requested datasets. Edit each
`source.data_path` to the downloaded dataset directory containing `data/train`,
`data/valid` and `data/test`, and choose separate output paths. Then run:

```sh
MPLBACKEND=Agg python -m operatorbench.runner operatorbench/examples/well.json 0
# Use index 1 for helmholtz_staircase; omit the index to run both cases.
```

The example trains all three models with official membership (`folds: [0]`), two history frames
and six total stored frames. Adjust the task for your experiment. Fields must
have compatible stored evolution axes, timestamps and spatial coordinates.
The Helmholtz task selects `"static_fields": ["mask"]`. Static fields are
appended once after the flattened history channels at every prediction step;
they are never forecast or included in the dynamic normalization scales. For
two pressure channels and two history frames, each model receives five input
channels and predicts two output channels. Campaigns derive these counts
automatically. SNO and LSNO accept square integer sizes or rectangular
`[height, width]` grids and an explicit `static_channels` count. Existing
generated-data experiments retain their square-grid declarations.

The example follows the Well baseline's architecture-default boundary approach:
Fourier/shearlet convolutions and LSNO sampling retain their periodic extension,
with no Neumann, outflow or radiation constraint imposed on predictions.
`architecture.json` records this policy.
The staircase mask supplies geometry information; it does not clamp predictions
or exclude pixels from the full-grid losses and metrics. The physical radiative
layer boundaries are periodic in x and zero-gradient in y; the staircase has
a sound-hard Neumann surface and outgoing radiation conditions.

Both example sources explicitly use `"nonfinite_policy": "nan_to_num"`.
Datum converts spatial-field NaNs to zero and infinities to the source dtype's
finite limits, recording the policy and replacement counts in record metadata.
Raw files are never edited. The default remains `"error"`; coordinates, scalar
parameters and boundary metadata remain strict under either policy. Conversion
happens before train-only max-absolute fitting. This preserves the baseline's
NaN-to-zero behavior with this scaling, but is not a reproduction of its
normalization/training protocol: its formatter converts values after dataset
normalization. Float64 values outside float32 range still fail adaptation.
See the [paper's benchmark methodology](https://arxiv.org/pdf/2412.00568#page=45)
and [official formatter](https://github.com/PolymathicAI/the_well/blob/master/the_well/data/data_formatter.py).

Every model run saves `data.json` schema 2: its declared source and conversion
policy, selected dynamic/static fields and frames,
exact record and group IDs for each role, and channel/grid layout. Workers,
resume and plots replay it. Adding, removing or moving a native shard changes
membership and is rejected on replay. The snapshot is not a content checksum:
replacing values without changing identities is not detected by membership.
Keep the raw collection immutable and record its release/revision.
Existing schema-1 runs must be rerun with the current configuration; no saved-run
migration is provided.

Well data stay on disk. A batch reads complete source trajectories and packs
only the selected fields and frame prefix. Windows from the same trajectory
share a read within a batch. Multiwindow training also retains the most recent
trajectory per loading worker, reusing it across consecutive batches. There is
no full-dataset tensor or expanded-window cache. `execution.workers`, `pin_memory`, `persistent_workers`,
`prefetch_factor` and `multiprocessing_context` control loading. Prefetch defaults
to one batch per worker, and workers persist by default when enabled. The
example uses zero workers. Well loading also supports spawn, forkserver and
fork workers where the platform provides them. Spawn/forkserver serialize only
the source configuration and fixed file index; each worker opens files on demand.
Use a guarded entry point (`if __name__ == "__main__":`) when launching workers
from a Python script. Choose loading controls for your server and measure I/O.
Each read still loads all stored fields/times before selection, so bounded
prefetch does not make individual HDF5 reads smaller.
Use `training.rollout_steps` and `training.window_stride` to select
[sliding training windows](#sliding-training-windows) from the available prefix.

LSNO transport pretraining supports both generated and Well sources. Enable it
with `"pretraining": {"enabled": true, "epochs": 10}`. It uses every one-step
window from the training role, sharing each source read within a batch and
retaining one recent trajectory per lazy worker. Static conditioning remains
unchanged. Generated cases retain cross-validation through their per-case
split/fold settings; Well cases retain their official assignments.

## Data scaling

The standalone functions in `operatorbench.data.normalization` fit a per-channel
maximum absolute value from training trajectories and apply or reverse that
scale. They preserve zero and do not clip validation or test values. An all-zero
training channel is rejected because its fitted scale would be zero.

Use `fit_max_abs` for an eager trajectory tensor, or
`fit_trajectory_max_abs` for a dataset loaded on demand. The latter checks its
references against the supplied training membership before reading values;
see the on-demand normalization example below.

`RolloutTraining` accepts an explicit `normalization_scale` tensor. It uses
that scale for training and loss calculations, restores validation and test
predictions to physical units for relative L2, and includes the scale in its
checkpoint state. The caller must supply scales fitted on the selected fold's
training trajectories.

Set `training.normalization` to `"max_abs"` to enable scaling or `"none"` to
use physical values directly. If omitted, it is `"none"`. The example enables
max-absolute scaling. The coordinator fits once per model run using only its
selected training role. Well fitting reads trajectories sequentially, retaining
only channel statistics between reads. `normalization.json` records the source,
task, layout, fold, training record/group identities and scales. The
saved statistics are checked on resume and must match each checkpoint's scales.
Pretraining and joint training use the same scale. Validation and test relative
L2 and prediction plots use physical units; the per-step training and validation
losses use normalized units. Datum's saved fields remain in physical units.
Stage messages show the per-channel scales when fields are normalized or
predictions are restored to physical units, including for saved plots and
multi-model comparisons.

## Rollout images

To evaluate the saved models in a fold on new independent trajectories at a
different grid size or forecast horizon:

```bash
python -m operatorbench.inference.independent /path/to/problem 0 \
  --grid-size 128 --steps 100 --seed 2027 --count 16 \
  --workers 4 --device cuda --gif-stride 5 --output /path/to/new-evaluation
```

`--steps` is the number of predicted frames. Datum generates the training
history plus that many target frames, using the same observation spacing and
physical parameters as the saved problem. The seed must differ from the
original data seed; generated groups are also checked against the entire
original population. All selected models use the same new test trajectories.

The evaluation rebuilds SNO and LSNO for the requested grid while preserving
the checkpoint's training-grid conventions. It restores each model's saved
normalization scale. Outputs include `data/`, physical-unit `predictions/`,
`evaluation.json`, `metrics.json`, `per_step.csv`, a comparison chart, and
field and signed-error plots for the first five trajectories. A GIF in
`plots/gifs/comparison/` shows the numerical solution and every model's
prediction and signed error in separate rows. Individual model GIFs are also
saved in `plots/gifs/`. `--plot-count` controls the number of trajectories shown in both
plots and GIFs; set it to zero to disable both. `--gif-stride` defaults to 5:
the animation shows every fifth forecast and always includes the final one.
Each frame displays its actual forecast step and simulation time. This stride
only changes the GIF; data, predictions and metrics retain every forecast step.
GIF field colors use the numerical trajectory's overall minimum and maximum;
predictions outside that range are displayed at the nearest color limit. Signed
errors are calculated from the original predictions.
The output folder must not
already exist. The best checkpoint is selected when available; otherwise the
last checkpoint is used.

`--grid-size` sets the independent evaluation's observation grid. Evaluation
inherits an explicit solver resolution from training. Use `--solver-grid-size`
to replace it, for example `--grid-size 128 --solver-grid-size 512`.
Use `--max-step`,
`--max-steps` or `--solver-dt` to adjust applicable numerical integration
settings for a finer grid or longer trajectory. Check solver convergence for
the selected problem. The current evaluation runs models on one device.

Compare saved models on the held-out trajectories of one problem and fold:

```bash
python -m operatorbench.comparison /path/to/problem 0 --device cuda --steps 15
```

The command replays each run's `data.json` declaration and official or generated
test membership, loading selected trajectories through the shared source adapter. It loads each run's best checkpoint, or
its last checkpoint when no best checkpoint exists. Without `--steps`, it evaluates the entire saved forecast;
`--count` can limit the number of test trajectories. By default it saves
`comparisons/fold-0-metrics.png` under the problem directory. Use `--output`
to select another path. All selected models must use the same history length.
Selected runs must have matching source/task/membership snapshots. Model
normalization scales come from the checkpoints. These identity checks do not
prove that raw numerical bytes are unchanged.

The curve averages each trajectory's relative L2 at each forecast step. Its
error bars are placed at the curve markers and show one population standard deviation across test trajectories;
their lower ends stop at zero. The table shows means and standard deviations
across trajectories for one-step and final-step relative L2, final mean square,
and the per-trajectory peak ratio averaged over channels with nonzero reference
peaks. For vorticity cases,
the mean-square entry is enstrophy, defined as half the mean squared vorticity.
Statistics and plots use physical units. With one test trajectory, all reported
standard deviations are zero. Mean square and enstrophy values, including their
reference values, are shown in scientific notation.

`plot_rollout_comparison` accepts a numerical forecast and named predictions as
arrays shaped `(forecast_steps, height, width)`. Select a channel first. The
first, middle and last steps are shown by default; `first_frame` identifies the
first forecast frame in the original trajectory. Field panels use a shared
color scale. Optional error panels show prediction minus numerical solution on
a shared symmetric scale.

```python
from operatorbench.visualization.rollout_plots import plot_rollout_comparison, save_rollout_gif
import matplotlib.pyplot as plt

# reference and prediction contain one scalar field per forecast step.
figure, axes = plot_rollout_comparison(
    reference, {"LSNO": prediction}, first_frame=10, show_error=True
)
figure.savefig("rollout.png")
plt.close(figure)
save_rollout_gif(reference, prediction, "rollout.gif", first_frame=10, model_name="LSNO")
```

Each model run saves images under `plots/predictions/train/` and
`plots/predictions/val/`, plus an `inspection.json` listing the record, group,
source and checkpoint for each image. Each figure shows the numerical field,
the prediction and their signed difference. Each selected trajectory also has
a GIF showing every forecast step with the same three panels. Field and error
color scales stay fixed throughout each GIF. The first five saved trajectories per
role are used by default. Each fold's comparison is saved under
`comparisons/<run.name>/fold-<fold>/` with its test record and model checkpoints
in `comparison.json`. All models use the first saved test trajectory in that
fold. The comparison selects checkpoints using validation, without using test
results for selection. At least the configured number of trajectories must be
available in both training and validation roles.

To regenerate plots for a saved model without training, use its run directory:

```sh
python -m operatorbench.runner --plot-run /path/to/runs/history-10-mse-maxabs-lsno-fold-0
```

This uses CPU and plots five trajectories per role by default. Set
`--trajectories-per-role 2` to change the count, or `--plot-device cuda` to use
one visible GPU. The selected checkpoint and completed-epoch metrics must exist.
The command refuses to plot a model run while another process owns its run lock;
other models and jobs can continue. It reads the saved data but does not retrain
or change checkpoints.

To compare every completed model run for a problem, use the problem's data
directory rather than a model run directory:

```sh
python -m operatorbench.runner --plot-comparison /path/to/diffusion_isotropic
```

This discovers completed runs, uses each run's best validation checkpoint and
places every run in its own row with signed error panels. It creates separate images for each fold,
history length and trajectory length, using the first saved test trajectory in
that fold. Outputs and checkpoint provenance are saved under
`comparisons/saved-models/`. Plotting uses CPU by default; `--plot-device cuda`
selects a visible GPU. Active or incomplete runs are not included.

For the example's first fold, the relevant output is organized as:

```text
diffusion-data/
  runs/
    history-10-mse-maxabs-lsno-fold-0/
      data.json
      normalization.json
      checkpoints/
      metrics/
      plots/loss.png
      plots/predictions/train/
      plots/predictions/val/
      plots/predictions/inspection.json
      result.json
    history-10-mse-maxabs-sno-fold-0/
    history-10-mse-maxabs-fno-fold-0/
  comparisons/history-10-mse-maxabs/
    plan.json
    fold-0/channel-000.png
    fold-0/comparison.json
```

## Data source declarations

`operatorbench.data.data_config` defines a per-case source, membership policy and
forecast task. It supports generated Datum sources and the two supported Well
datasets. The experiment runner consumes these declarations through
`load_source_case`. Generated experiments retain eager loading; Well joint
training and transport pretraining load complete trajectories on demand.

```python
from operatorbench.data.data_config import parse_case_config

generated = parse_case_config({
    "name": "diffusion",
    "artifact_path": "runs/diffusion",
    "source": {
        "kind": "generated",
        "provider": "datum",
        "source_id": "diffusion",
        "problem": "controlled_diffusion",
        "n_records": 12,
        "generation_seed": 31,
        "parameters": {"N": 16, "T": 6, "dt": 0.01},
    },
    "split": {"policy": "group_kfold", "n_splits": 3, "seed": 43},
    "folds": [0, 1, 2],
    "task": {"fields": ["state"], "history": 2, "frames": 6},
}, base_dir="/project")

well = parse_case_config({
    "name": "radiative-layer",
    "artifact_path": "runs/radiative-layer",
    "source": {
        "kind": "external",
        "provider": "the_well",
        "source_id": "radiative-layer",
        "dataset_id": "radiative-layer-release-1",
        "dataset_name": "turbulent_radiative_layer_2D",
        "data_path": "datasets/turbulent_radiative_layer_2D",
    },
    "split": {"policy": "official"},
    "folds": [0],
    "task": {
        "fields": ["density", "pressure", "velocity"],
        "history": 2,
        "frames": 6,
    },
}, base_dir="/project")
```

Generated sources retain their recipe parameters and generation seed. Splits
may use `group_kfold` or `repeated_holdout`; the latter declares `n_repeats`,
`n_val_groups`, `n_test_groups`, `test_policy` and `seed`. The ordered `folds`
list selects folds or repeats. Actual scientific groups are checked during
preparation. Worker counts remain execution settings.

Well cases require `split={"policy": "official"}` and `folds=[0]`. Zero
addresses the single native assignment; it does not request cross-validation.
Seeds, resampling counts and additional folds are rejected. The source supports
an optional `revision` and `nonfinite_policy` (`"error"` by default, or
`"nan_to_num"` for explicit spatial-field conversion); omitted revisions remain
unknown. A Well `data_path`
names the raw directory containing `data/train`, `data/valid` and `data/test`.
`artifact_path` separately declares where experiment outputs will be stored.

The task selects complete fields in the stated order, including all components
of a vector field in their declared order. It selects the first `frames` stored
observations, with the first `history` as context. Field existence, static versus
evolving fields, shapes, available frames and physical times are checked when
the record adapter runs. Optional `task.static_fields` selects ordered, distinct
static input fields, disjoint from the forecast fields. It defaults to an empty
list. Masks are never implicitly forecast channels.

Parsing returns immutable `CaseConfig`, `ForecastConfig` and Datum source/split
objects without opening datasets, generating records or importing training
libraries. Relative paths require an absolute `base_dir` and are joined without
resolving symlinks, expanding variables or removing `..`. Identical Well input
and output paths are rejected; actual filesystem aliases and output placement
must be checked before writing. Direct typed construction is also available;
`CaseConfig.artifact_path` must then already be absolute.

## Record adaptation and on-demand trajectories

`operatorbench.data.trajectories.adapt_record(record, task)` packs a Datum record into
an owned, contiguous NumPy float32 array with shape `(time, x, y, channel)`.
The x axis is the model's height axis and y its width axis. The adapter supports
rectangular grids, generated channel-bearing fields, and Well scalar/vector
fields. It uses declared axes, preserving requested field order and each field's
native component order. It does not interpolate, broadcast missing dimensions,
apply normalization or interpret boundary conditions.

The result retains the record/group reference, source ID, provenance, selected
field metadata, coordinates and units. `trajectory.channels` identifies each
output channel by separate field and component names; a scalar has component
`None`. Unknown units remain `None`. `trajectory.context` and `trajectory.targets`
are views of the first `history` frames and remaining selected frames. Modifying
these owned arrays cannot change the original Datum record.

Selected static fields are packed separately into `trajectory.static_values`,
shape `(x, y, static_channel)`, with descriptions in `trajectory.static_channels`.
They are not repeated across time. Static fields must have no evolution axis,
contain both spatial axes, and match the forecast grid and coordinate units.
The static array has zero channels when none are selected. `SourceCase.trajectory`
returns `(values, static_fields)` as CPU tensors, with `None` for absent static
inputs, reading both arrays in one source access.

All selected forecast fields must be evolving, contain time/x/y coordinates, and agree
on their grid, selected timestamps and coordinate units. Missing dimensions,
extra axes, insufficient frames and values that overflow float32 are rejected.
Spatial coordinate order is preserved, including descending coordinates.
Different records retain their own physical timelines and grids; equal sampling
intervals or one shared time vector are not required. Cross-trajectory shape and
channel compatibility must be checked when constructing batches.

`TrajectoryDataset` takes explicit membership references, a record-reading
callback and a forecast task. Construction and `len()` read no records. Each
integer access reads exactly one record, checks its record/group identity, then
adapts it. It preserves membership order and caches no trajectories. For the
`well` declaration above:

```python
from datum.sources.well import index_well
from operatorbench.data.trajectories import TrajectoryDataset

collection = index_well(well.source)  # Reads file headers to establish membership.
roles = {
    role: TrajectoryDataset(
        references=getattr(collection.membership, role),
        read_record=collection.read,
        task=well.task,
    )
    for role in ("train", "val", "test")
}

trajectory = roles["train"][0]  # Reads one complete source trajectory.
context, targets = trajectory.context, trajectory.targets
times = trajectory.times
```

Official Well roles are used directly; the experiment's `val` references still
read records with native `official_split="valid"` provenance. A Well read loads
all fields and stored times of one trajectory before the adapter selects the
requested prefix. This is trajectory-level loading, not frame/chunk streaming.
The adapter retains source boundary metadata without applying boundary rules.

Generated data uses the same interface. For an already prepared generated case:

```python
from datum.preparation import load_prepared

records, plan = load_prepared(generated.artifact_path)
by_id = {record.record_id: record for record in records}
membership = plan.folds[generated.folds[0]]
training = TrajectoryDataset(membership.train, by_id.__getitem__, generated.task)
trajectory = training[0]
```

Generated preparation remains eager on disk; only its adaptation is deferred
until access. Dataset memory and process serialization also depend on its
callback. The rollout loaders and train-only fitting below can consume these
datasets. The runner uses this on-demand path for Well sources and eager
tensors for generated sources. Transport pretraining uses the same source path
with a one-step forecast and stride one, sharing reads across adjacent windows.

### Batching on-demand trajectories

`make_trajectory_loaders` consumes the explicit train/val/test datasets and a
shared `TrajectoryLayout`. The layout contains the selected tensor shape,
channel descriptions and coordinate units. It can come from known metadata or
one explicitly read training example. Loader construction reads no records;
each requested sample is checked against the layout, including samples in
later batches and other roles. Different timestamps and physical coordinate
values are allowed when tensor shape, channel meaning and units match.

```python
from operatorbench.data.batches import TrajectoryLayout, make_trajectory_loaders

layout = TrajectoryLayout.from_trajectory(roles["train"][0])
loaders = make_trajectory_loaders(
    **roles,
    layout=layout,
    batch_size=4,
    workers=0,
    seed=17,
)
for epoch in range(500):
    loaders.set_epoch(epoch)
    for context, targets in loaders.train:
        pass  # Both are CPU float32 tensors, ready for the training loop.
```

The example performs one explicit read to obtain its layout; the loaders do
not cache that example or scan the remaining collection. With the default full
forecast, each sample reads one trajectory. Sliding training windows share
source reads within each batch and retain one recent trajectory per worker
between batches. `torch.from_numpy` shares the adapter-owned array before
collation assembles a batch, avoiding an extra full-array copy.
No normalization runs in the loader. Metadata remains available through the
original datasets; only context/target tensors enter worker result queues.

For loading throughput, both `make_loaders` and `make_trajectory_loaders` accept:

- `workers`: use worker processes to overlap loading and training. With zero
  workers, reads happen in the caller process without reader serialization.
- `persistent_workers`: defaults to true when workers are enabled, keeping
  processes alive between epochs. Set false to release them after iteration.
- `prefetch_factor`: positive batches queued per worker, default one; ignored
  with zero workers. Increasing it can hide I/O latency but uses more memory.
- `pin_memory`: defaults to false; enable it when the consumer uses pinned host
  batches for accelerator transfers. The loader does not probe a GPU.
- `multiprocessing_context`: an optional supported start-method name. Otherwise
  the platform default applies; no start method is forced.

Each iterated role has its own worker pool. Training plus validation can keep
`2 * workers` processes per rank alive, and their queues are separate. Memory
includes prefetched batches, sources needed for the current batch and each
training worker's most recently cached trajectory. Complete source arrays can
be much larger than the selected frame prefix. Source files must remain
unchanged while loaders are in use. Tune workers and prefetch to
the source storage and available host memory; these controls do not eliminate
the Well reader's complete-trajectory I/O.

Spawn/forkserver need picklable reader callbacks and are checked before workers
start. `WellCollection.read` supports these contexts by serializing its fixed
file index and source configuration, preserving official membership. Mappings
of already loaded Datum records still contain immutable mappings that cannot
be pickled; use zero workers or appropriate fork workers for those readers.
The loader returns a clear setup error for incompatible readers instead of launching a
worker that fails later. Server GPU throughput has not been measured.

Role references must be disjoint in record and scientific-group identity.
Distributed loaders retain every original sample and pad to equal rank lengths.
Training repeats the seeded order's first windows. Uneven held-out loaders return
`{"data": (context, targets[, static_fields]), "valid": bool[batch]}`;
only `valid=True` assignments may enter metric sums and counts. Divisible roles
retain ordinary tensor tuples. `RolloutTraining` handles both forms, including
ranks with only padding. Pass the same seed, world size and epoch to each rank,
with its own `rank`. Final partial batches are retained. The generated tensor loader
and its existing pretraining path remain available.
Validation and test accumulate float64 metric sums and unique-trajectory counts,
then synchronize them once per epoch before division and checkpoint selection.
Transport-only pretraining uses the same padded training sampler.

### Fitting normalization from training trajectories

`fit_trajectory_max_abs` accepts one `TrajectoryDataset`, its authoritative
`FoldMembership` and the shared `TrajectoryLayout`. References must exactly
match `membership.train`, including record IDs, group IDs and order. A subset,
reordered role or held-out role is rejected before any source values are read.
For Well, pass `collection.membership`; for generated data, pass the selected
saved `plan.folds[index]`. No split is generated or changed during fitting.

Using the `roles`, `layout` and `loaders` from the examples above:

```python
from operatorbench.data.normalization import (
    fit_trajectory_max_abs, normalize, denormalize,
)

scale = fit_trajectory_max_abs(
    roles["train"], membership=collection.membership, layout=layout,
)
for context, targets in loaders.val:
    normalized_context = normalize(context, scale)
    normalized_targets = normalize(targets, scale)
    physical_targets = denormalize(normalized_targets, scale)
```

Fitting makes one sequential pass, reading each training record exactly once.
It includes both history and target frames from the selected fields and frame
prefix. Every record must match the declared shape, channel descriptions and
coordinate units; physical coordinates and timestamps may differ. The fitting
function receives no validation or test dataset and never reads their values.
Its membership check verifies the supplied declaration, not the origin or
independence of undeclared records.

The result is an independent float32 CPU tensor with one scale per channel.
Training maxima bound normalized training values by one in absolute value;
validation and test values can exceed that bound and are not clipped. A channel
may be zero in individual records, but must be nonzero somewhere in training.
Physical source arrays are unchanged.

Only channel statistics survive between reads. The adapter array shares storage
with Torch, and signed minimum/maximum reductions avoid a full absolute-value
copy. The reader still loads a complete source trajectory before adaptation.
Fit once before training and reuse the scale for every role and epoch; move it
to the batch device once, or pass it as `RolloutTraining(normalization_scale=scale)`
so the registered buffer follows the module. Fitting is sequential and does not
start data-loader workers. The runner saves fitted statistics once; training,
evaluation, plotting and resumed workers reload them without refitting.

## Experiment configuration

The `models` object selects the models and their order. Set each case's `folds` to
choose its saved assignments and `visualization.trajectories_per_role` to choose
the number of train and validation examples plotted for each model. For example:

```json
"models": {
  "lsno": {"shears": "auto", "core_width": 10},
  "fno": {"hidden_channels": 20, "n_modes": [24, 22]}
}
```

The runner obtains history, channel count and grid size from the selected task and
source layout, and saves each model's resolved settings with its run. Omitted
architecture parameters use the model's defaults.

For LSNO and SNO, `"shears": "auto"` chooses `[1, 1, 2, 2, 4, 4]` for
training grids up to 128 and `[1, 1, 2, 2, 4, 4, 8]` for larger grids. Supply
a list instead to choose the schedule explicitly. The comparison resolves the
automatic choice separately for each case. Constructor values are checked when
the models are built.

For LSNO, `"warp_sigma": "auto"` uses the grid-dependent default smoothing;
set a positive number to choose it explicitly in training-grid pixels.

```python
from operatorbench.experiments.experiment_config import load_comparison

settings = load_comparison("operatorbench/examples/all_experiments.json")
print(settings["experiment"]["data"]["cases"][0]["artifact_path"])
```

This loader only reads and validates settings. It does not generate data or
train models. The runner creates a resolved single-model configuration for
each model and fold before launching its worker.

The `run.name` names a comparison within each case, and `run.seed` controls
training. No `run.case` is needed: the runner selects each problem from
`data.cases`. In comparisons, the best validation checkpoint is always selected
regardless of `run.test_checkpoint`.

Paths to preparations are resolved relative to the configuration file. Data
generation workers are `data.workers`; batch loading workers are
`execution.workers`. Batch size is per device. Each model run uses
`runs/<run.name>-<model>-fold-<fold>/`. The `run.seed` is the training seed;
generation and splitting use their own configured seeds.

Omitted model and training settings are filled with their defaults. Pretraining
defaults to enabled for an LSNO experiment, with one tenth of the joint epochs.
It is disabled for FNO and SNO. Comparisons use the best validation checkpoint;
`run.test_checkpoint` applies to the single-model `run_experiment` API. The
standalone trainer API saves only the last checkpoint by default.

Loading checks configuration structure, common setting ranges and compatible
history/channel counts. It does not create data or models; recipe-specific
settings and remaining model constructor values are checked by those components.
Use `selected_case(settings)` with `data.case_data.load_source_case` to load data
from the resolved experiment. `models.model_config.build_model(settings["model"])`
constructs its model; `load_model(path)` reads a standalone model declaration.

## Experiment files

After loading and validating a source case, create its run under `artifact_path`:

```python
from operatorbench.experiments.experiment_files import (
    create_pretraining, create_run, save_result, set_status, verify_run,
)

# settings comes from load_experiment; case comes from load_source_case.
architecture = {"model": settings["model"]["model"],
                "parameters": settings["model"]["parameters"]}
run = create_run(settings, architecture=architecture,
                 data_snapshot=case.snapshot, source_revisions=None)
set_status(run, "running")

# For an LSNO run with transport pretraining:
stage = create_pretraining(run)
set_status(stage, "running")
# Run pretraining and save its actual results here.
# save_result(stage, pretraining_result)
# set_status(stage, "completed")

# After training and evaluation:
# save_result(run, evaluation_result)
# set_status(run, "completed")
```

The created directory contains `config.json`, `architecture.json`, `data.json`
and `run.json`. The architecture is supplied by the caller; this module does not
inspect the model. `run.json` records the case, fold, training seed, package
versions, supplied source revisions and hashes of the saved run declarations.
Generated cases additionally hash Datum's preparation, split and manifest files;
Well cases save exact official membership without creating generated data files. Unknown revisions and unavailable package versions
are `null`. Creating an existing run or result fails without overwriting it.

The caller sets status to `running`, then `completed` after saving a nonempty
result, or `failed` if the stage fails. A failed or interrupted running stage
can be marked running again. Only one process should update a run. JSON files
are published as complete files; an interrupted creation can leave an
incomplete run directory that must be inspected manually.

Before resuming, call `verify_run(run, settings)` and replay `load_source_case`
with the saved snapshot as `expected`. Verification detects changes to saved
configuration, architecture, snapshot and normalization files; source loading
compares the live membership to that snapshot before trajectory reads. It does not independently verify
trajectory arrays, the checkpoint, source revision or dependency compatibility.
The recorded preparation path is absolute, so moving the data requires a new
run until relocation is supported. The runner coordinates this check and
distributed writes. The Well campaign driver adds per-model and combined
evaluation reports after the runner's scalar test pass.

## Model configuration

Create a model from a JSON file using the settings in
[model.json](examples/model.json):

```python
from operatorbench.models.model_config import load_model

model = load_model("operatorbench/examples/model.json")
```

Set `model` to `fno`, `sno` or `lsno`. The `parameters` object accepts the
selected model's constructor parameters. Settings omitted from the file use
the constructor defaults; unknown names and duplicate keys raise errors.
For example, an SNO configuration can specify its frequency bands as:

```json
{
  "model": "sno",
  "parameters": {
    "history": 10,
    "channels_per_frame": 1,
    "grid_size": 64,
    "train_grid_size": 64,
    "shears": [1, 1, 2, 2, 4, 4],
    "hidden_channels": 20,
    "n_layers": 4
  }
}
```

For LSNO, `shears` configures its shearlet core and `warp_modes` configures
the Fourier layers in its transport predictor:

```json
{
  "model": "lsno",
  "parameters": {
    "history": 10,
    "channels_per_frame": 1,
    "grid_size": 64,
    "train_grid_size": 64,
    "shears": [1, 1, 2, 2, 4, 4],
    "core_width": 10,
    "core_layers": 4,
    "warp_flows": 2,
    "warp_width": 8,
    "warp_modes": 8,
    "warp_layers": 3,
    "warp_sigma": null,
    "warp_steps": 7,
    "warp_scale": 20.0,
    "w_align": 0.2,
    "w_v": 0.001
  }
}
```

This file configures a model only. Training is available through the Python API
or the unified experiment runner.

## Standard FNO baseline

```python
from operatorbench.models import FNO2d

model = FNO2d(
    in_channels=10, out_channels=1,
    hidden_channels=20, n_modes=(24, 22), n_layers=4,
)
y = model(x)  # x: (batch, 10, height, width); y: (batch, 1, height, width)
```

The model uses neuralop's `FNO` and `FNOBlocks`. Width 20 and four layers match
the reference baseline. On a sufficiently large grid, `(24, 22)` retains the
same 24 height frequencies and 12 real-FFT width frequencies as its 12-mode
Fourier layers. Other settings, including coordinate embedding, lifting,
projection and channel MLPs, are neuralop defaults, so the complete model is
not architecturally identical to the reference baseline.

Inputs must be nonempty float32 tensors with an even height. Odd heights are
rejected because neuralop 2.0.0's inverse shift produces incorrect results for
them. Odd widths are supported. The model returns a prediction tensor and can
be saved through PyTorch state dictionaries. Use the same constructor settings
when restoring a model.

## SNO frequency construction

```python
from operatorbench.layers import shearlet_basis, shearlet_windows

windows = shearlet_windows(64)                  # (57, 64, 33)
basis = shearlet_basis(64)                      # (57, 4, 64, 33)
fine_basis = shearlet_basis(128, reference_size=64)  # (57, 4, 128, 65)
```

The windows cover the real-FFT frequency grid. Their squared values sum to one
at each frequency. Each band uses its window power P = ψ² and P times a
standardized log-radius offset. For the low-pass band, the remaining two terms
are i P k_y / (1 + |k|) and i P k_x / (1 + |k|). Each has its own learned
channel matrix, so a long wave can shift in phase along either axis. On an
even grid, each term vanishes on its own axis's Nyquist line. Directional
bands use a standardized angular offset and an imaginary frequency along the
band direction, both weighted by P.

Sizes can also be `(height, width)` pairs. For example,
`shearlet_basis((128, 384))` has spatial Fourier shape `(128, 193)`.
The default shear schedule is `(1, 1, 2, 2, 4, 4)` through reference size 128;
larger reference grids use `(1, 1, 2, 2, 4, 4, 8)`. Pass `shears` to select
another schedule. For rectangles, the largest reference dimension selects the
schedule. The training grid determines the schedule and statistics
used for a different evaluation grid. On a different grid, the construction
keeps only frequencies strictly below each axis's reference Nyquist limit.
At the native grid all represented frequencies remain. Both grids represent
the same normalized periodic domain; grid aspect alone does not infer the
physical coordinate lengths.

The windows and basis are built on CPU as float32 and complex64, respectively.
Empty sampled bands keep their positions; undefined statistics produce zero
for the affected basis terms.

The learned shearlet convolution mixes channels using those four basis terms:

```python
import torch
from operatorbench.layers import ShearletConv2d

layer = ShearletConv2d(channels=10, size=64)
y = layer(torch.randn(2, 10, 64, 64))

# Evaluate the same learned weights on a finer grid of the same domain.
fine_layer = ShearletConv2d(channels=10, size=128, reference_size=64)
fine_layer.load_state_dict(layer.state_dict())
```

Inputs and outputs are float32 tensors with shape `(batch, channels, height,
width)`. An integer size remains shorthand for a square. Checkpoints record
the training reference size, shear schedule and basis version. Fresh SNO and
LSNO runs use the two-axis low-pass basis. Loading or resuming an older
checkpoint restores its original basis on the evaluation grid. Loading
requires the same reference size and shear schedule.

## SNO

```python
import torch
from operatorbench.models import SNO

model = SNO(history=10, channels_per_frame=1, grid_size=64)
history = torch.randn(2, 10, 64, 64)
prediction = model(history)  # (2, 1, 64, 64)
```

SNO uses neuralop's FNO and FNO blocks with `ShearletConv2d` in place of
Fourier convolutions. Its coordinates, lifting, skips, channel MLPs, activation
and projection are the same as the FNO baseline. It returns the prediction
directly, without a transport map or a latest-frame residual. Its default width
is 20 and it has four blocks.

`grid_size` is an integer square size or `(height, width)` pair. Height must be
even; width can be odd. `static_channels=0` defaults to an unconditioned model;
additional stationary channels follow the `history * channels_per_frame`
dynamic inputs and are never predicted. `train_grid_size` defaults to
`grid_size`, and `shears` selects the shearlet schedule. To use
weights trained at 64×64 on the same domain at 128×128:

```python
fine_model = SNO(history=10, channels_per_frame=1,
                 grid_size=128, train_grid_size=64)
fine_model.load_state_dict(model.state_dict())
```

Keep the other settings the same. Shearlet coverage is determined by the shear
schedule and training grid. Neuralop requires an internal mode shape, which is
derived from the configured grid and does not select SNO's spectral bands.

LSNO follows the reference's separate core architecture and adds transport and
a latest-frame residual. Comparing these SNO and LSNO models therefore also
compares their surrounding architectures.

## LSNO

```python
import torch
from operatorbench.models import LSNO

model = LSNO(history=10, channels_per_frame=1, grid_size=64)
history = torch.randn(2, 10, 64, 64)
prediction, auxiliary = model(history)

print(prediction.shape)            # (2, 1, 64, 64)
print(auxiliary["z_last"].shape)   # transported latest frame
print(auxiliary["reg"])           # weighted velocity penalty

model.warp_only = True             # transport-only prediction for pretraining
```

`channels_per_frame` is the number of field components in one frame: for
example, one for temperature or two for a two-component velocity field.
History channels are ordered by time, then field component. With two components
and two frames, the order is `[t0_c0, t0_c1, t1_c0, t1_c1]`. The model predicts a
periodic transport map from the whole history, samples each dynamic channel with
bicubic interpolation, and adds a shearlet correction to the transported latest
frame. The shearlet core receives periodic coordinates; its final projection
starts at zero. The default core has four blocks of width 10 and the warp has
two flows.

With `static_channels > 0`, the stationary channels follow the dynamic history
and condition the transport predictor. They are not sampled through the learned
map: the core receives transported dynamics and the original stationary inputs.
The residual, alignment output and prediction contain only dynamic channels.

`auxiliary["reg"]` is `w_v` times the sum of the mean squared velocities,
including the uniform drift in each flow. During joint training, the loss
function uses the model's `w_align` coefficient to weight the alignment error
against the target. Transport-only pretraining uses the velocity penalty.

`grid_size` is an integer square size or `(height, width)` pair used by the model
instance, including during training. `train_grid_size` defaults to the same value. To evaluate weights
trained at 64×64 on a 128×128 grid:

```python
fine_model = LSNO(history=10, channels_per_frame=1,
                  grid_size=128, train_grid_size=64)
fine_model.load_state_dict(model.state_dict())
```

Keep the other settings the same. Both grids must describe the same periodic
domain; the shearlet training-grid settings are checked on load. An explicit
`warp_sigma` is a scalar or `(height, width)` pair in training-grid pixels.
Each value scales by its current/reference axis ratio. Defaults are
`(4 * height / 256, 4 * width / 256)` pixels; square grids retain the scalar
behavior.

Construction checks transport settings against the current grid. With
`warp_modes=m`, height must be at least `2*m` and `width//2 + 1` must be at
least `m`. An 8×8 grid supports at most four warp modes; the default eight
requires a square grid of at least 16×16. The Gaussian radius
`ceil(3 * effective_sigma)` must fit within each corresponding axis after
scaling from the training grid. Incompatible settings raise a configuration
error during construction, before comparison training starts. Modes and
smoothing scales are never reduced automatically.

## Stream-function warp

`StreamWarp` predicts one periodic stream function and one spatially uniform
drift vector per flow and sample. The drift head reads spatially averaged
features of the input history. For each flow the velocity is
`(drift_x + D_y psi, drift_y - D_x psi)`, where `D_x` and `D_y` are centered
periodic differences. These differences sum to zero over the grid, so the
drift gives the flow its spatial mean and preserves discrete incompressibility.
Both output heads start at zero, giving an identity map at initialization.
Each velocity is integrated for unit time by scaling and squaring, then the
resulting maps are composed.

Loading an older, stream-only checkpoint sets the drift to zero and reproduces
its original transport map. Resuming training retains the Adam moments of the
existing parameters and trains the new drift head from zero.

```python
import torch
from operatorbench.layers import StreamWarp, periodic_sample

warp = StreamWarp(in_channels=10, flows=2, modes=8, sigma=1.0)
history = torch.randn(2, 10, 64, 64)
mapping, velocities = warp(history)
transported = periodic_sample(history, mapping, mode="bicubic")
```

The map has shape `(batch, height, width, 2)` with coordinates ordered
`(x, y)` along the width and height axes, respectively. Each velocity has
shape `(batch, 2, height, width)`. The map gives the input location sampled
at each output pixel. For example, uniform advection moving a pattern
`p` columns right and `q` rows down in one forecast step is represented by a
backward sampling drift of `(-2*p/(width-1), -2*q/(height-1))` in one flow,
with the stream and other flows at zero. A complete horizontal wrap spans
`2*width/(width-1)` in these normalized align-corners coordinates.
Inputs must be float32, and both axes must fit the requested Fourier modes and
Gaussian padding independently. `sigma` is a scalar or `(height, width)` pair
measured in pixels, with separable circular Gaussian smoothing. Interpolation
in the integration can introduce errors in area preservation and invertibility.

### Visualize shearlets

The visualization functions require Matplotlib, available through the
`operatorbench[visualization]` extra. In a notebook:

```python
import matplotlib.pyplot as plt
from operatorbench.visualization import (
    plot_shearlet_construction, plot_shearlet_scale, plot_shearlet_tiling,
)

# Show the cones and full-plane directional tiling.
fig, axes = plot_shearlet_tiling(128, band=18)
plt.show()

# Show the directions at one radial scale.
fig, axes = plot_shearlet_scale(64, scale=4)
plt.show()

# Follow one window through the four basis terms.
fig, axes = plot_shearlet_construction(64, band=18)
plt.show()
```

The tiling figure shows the lowpass region, the horizontal and vertical cones,
and the dominant band at each frequency. `band` optionally highlights a band.
The windows overlap, so the boundaries show where the strongest band changes,
not the full support of each band. The negative horizontal frequencies are
reflected from the stored real-FFT plane for display. If `reference_size`
differs from `size`, frequencies excluded by the basis cutoff are shaded.

The construction figure shows all-window coverage, scale coverage, the chosen
window and its four basis terms. It shows the normalized frequency windows,
not the separate unnormalized radial and angular factors. Frequencies use the
stored real-FFT half-plane: `kx >= 0`, with `ky` centered.

To inspect a different evaluation grid, use for example
`plot_shearlet_construction(128, band=18, reference_size=64)`. The window
panels are shown before the transfer cutoff; the basis panels include it. All
functions return a Matplotlib figure and axes; use `fig.savefig(...)` to save
or `plt.close(fig)` when finished.

## Data

Generated and Well experiments use the same `load_source_case` entry point.
Select a case from a campaign, then load its declared fold:

```python
from operatorbench.data.case_data import load_source_case
from operatorbench.experiments.experiment_config import load_comparison, selected_case

settings = load_comparison(
    "operatorbench/examples/all_experiments.json", case_index=8,
)["experiment"]
case = load_source_case(
    selected_case(settings), settings["run"]["fold"],
    workers=settings["data"]["workers"],
)
# This selected case generates diffusion trajectories and retains eager tensors.
train = case.eager.train.trajectories
context = train[:, :case.history]
targets = train[:, case.history:]
print(context.shape, targets.shape)
```

`task.frames` selects the available frame prefix. Validation and test use its
first `task.history` frames as context and every remaining frame as a forecast
target. Training uses the sliding-window policy below, or the same full forecast
when no training rollout length is set. A missing generated preparation is
created once; an existing preparation must match its source and split settings.
Well cases read their official membership and load trajectories on demand.
Neither source path refits or resamples saved membership during replay.

Both use the shared record adapter, retaining field/component order, units and
identities. Forecast tensors use `(trajectory, time, x, y, channel)` in eager
roles, and static conditioning uses a separate spatial tensor. Compatible
layouts do not require identical physical coordinates or timestamps across
records. The adapter preserves those coordinates on each trajectory. Loading
does not normalize values; training applies the explicitly configured scale.

For multiple generation workers in a Python script, call `load_source_case`
inside `if __name__ == "__main__":`. Generated roles remain eager and require
host memory for the selected population; Well roles remain on disk. The removed
`data.load_case` API and its separate data/rollout JSON format are replaced by
this source-case API. `data/containers.py` defines the eager containers.

### Trajectory batches

```python
from operatorbench.data.batches import make_loaders

loaders = make_loaders(case.eager, batch_size=20, workers=0, seed=17)
for epoch in range(500):
    loaders.set_epoch(epoch)
    for context, targets in loaders.train:
        pass  # consume the batch in a training loop
```

`batch_size` is per rank and counts training windows. Training shuffles trajectory
order and then window starts within each trajectory; validation and test use
saved order. Call `set_epoch` before each training epoch to change the seeded
permutation. A final partial batch is kept. Generation workers (`data.workers` in JSON) and
loading workers (`workers` above) are separate settings.

The loader also accepts the worker persistence, bounded prefetch, pinned-memory
and process-context controls described under on-demand batching above.

For distributed use, each process passes the same `world_size`, seed and epoch,
and its own zero-based `rank`. Uneven roles pad to equal rank lengths as described
under on-demand batching: training repeats prefix windows; held-out repeats
carry zero metric weight. For example, nine validation trajectories on eight
ranks produce sixteen assignments, of which nine contribute to metrics.
The global batch size is `batch_size * world_size` for a
full batch. Lightning keeps these samplers and advances the training epoch automatically.
Loader sampler tests do not establish multi-GPU training.

### Sliding training windows

Set `training.rollout_steps` to the number of autoregressive target steps per
training window. `training.window_stride` controls the spacing of window starts
and defaults to one. Keep `task.frames` large enough to expose the desired
trajectory interval; setting it to history plus rollout length gives only one
window.

For example, a case with this task and training declaration uses all 100 frames:

```json
{
  "task": {"fields": ["state"], "history": 10, "frames": 100},
  "training": {"loss": "mse", "rollout_steps": 10, "window_stride": 1, "batch_size": 16}
}
```

With `T` selected frames, history `H`, training rollout `R` and start stride `S`,
the starts are `0, S, 2*S, ...` while `start + H + R <= T`. Each training
trajectory supplies `floor((T - H - R) / S) + 1` windows. The example therefore
has 81 windows per trajectory, with starts 0 through 80. Validation and test
each retain one fixed 90-step forecast per trajectory. Every original complete
window selected by the stride is retained; distributed padding may add prefix
repeats. Larger strides reduce the work.
More windows mean more optimizer updates per epoch, so compare training budgets
by updates or elapsed time as well as epochs.

Splits are assigned to complete trajectories before windowing. Normalization
still fits once on the complete selected training prefix, including its last
frame, without weighting overlapping frames multiple times. The window settings
do not affect LSNO's separate one-step transport pretraining.

Both `make_loaders` and `make_trajectory_loaders`, and the `TrajectoryData`
Lightning module, accept `rollout_steps` and `window_stride`. With an omitted or
null rollout length, training retains one full forecast per trajectory. The
seeded sampler keeps each trajectory's starts together to reuse lazy reads;
with multiple workers, a trajectory may be read by more than one worker.
Window arrays are views rather than a materialized expanded dataset.

[examples/sliding_windows.json](examples/sliding_windows.json) is a complete
generated-data campaign with history 10 and rollout 10. It works through the
same training path as Well cases. Resolved window settings are saved with each
run, and resume rejects changes to them. Saved runs created before these
canonical settings were added require a new run; existing input configurations
remain valid for fresh runs.

## Lightning joint training

The training module requires Lightning 2.6, available through the
`operatorbench[training]` extra. The following is a Python script example:

```python
import lightning.pytorch as pl
from operatorbench.data.case_data import load_source_case
from operatorbench.experiments.experiment_config import load_comparison, selected_case
from operatorbench.models.model_config import build_model
from operatorbench.training.rollout_training import RolloutTraining, TrajectoryData, make_trainer


def main():
    pl.seed_everything(17, workers=True)
    settings = load_comparison(
        "operatorbench/examples/all_experiments.json", case_index=8,
    )["experiment"]
    case = load_source_case(selected_case(settings), settings["run"]["fold"], workers=1)
    channels = case.layout.shape[-1]
    model = build_model({"model": "fno", "parameters": {
        "in_channels": case.history * channels + len(case.layout.static_channels),
        "out_channels": channels,
    }})
    data = TrajectoryData(case, batch_size=4, workers=0, seed=17)
    module = RolloutTraining(model, loss="relative_l2")
    trainer = make_trainer(
        output_dir="operatorbench/runs/diffusion-fno",
        accelerator="gpu", devices=8, strategy="ddp", max_epochs=500,
    )
    trainer.fit(module, datamodule=data)
    trainer.test(module, datamodule=data)


if __name__ == "__main__":
    main()
```

The per-rank batch size is four in this example: eight ranks therefore use a
global batch of 32 trajectories. Use a launch strategy supported by the runtime;
the eight-GPU configuration has not been tested here. Generate and save a
missing Datum case once before launching independent distributed processes so
they cannot attempt to create the same dataset concurrently. Each process needs
access to the saved data, and loading whole roles in each process can require
substantial host memory.

The module forecasts each batch's target interval, sums the training loss over
steps and performs one update per batch. Training windows can use a shorter
interval than the fixed validation/test forecasts. Defaults are Adam at learning rate
0.001 with weight decay 0.0001, StepLR every 100 epochs with factor 0.5, norm
clipping at 10, and 500 epochs. The loss, optimizer and scheduler settings and
clip threshold are configurable Python arguments. Choose `relative_l2` or
`mse` for the problem. Nonfinite values raise errors. LSNO joint training adds
its configured alignment and velocity terms.

Validation and testing use autoregressive predictions from their saved roles.
Validation does not select checkpoints or stop training. The output directory
contains a latest checkpoint under `checkpoints/last.ckpt` and epoch metrics
under `logs/version_*/metrics.csv`. Metrics include task, alignment and velocity
losses per forecast step, the summed training objective and full-rollout
relative L2. A resumed run writes a new versioned metrics file. To resume, pass
`ckpt_path` to `trainer.fit` with the same model, data and training settings;
the checkpoint restores model, optimizer, scheduler and epoch state, but does
not verify the original data or configuration for you.

The runner performs test-rollout evaluation; expanded scientific evaluation
remains to be added.

## Transport pretraining

For LSNO, this optional stage fits only the warp before joint training. It
uses every one-step window from the saved training trajectories. With 50 frames
and a history of 10, each trajectory supplies 40 windows. Validation and test
trajectories do not contribute windows or optimizer updates. `PretrainingData`
accepts either eager `CaseData` or a `SourceCase`, including lazy Well data.
It forwards the same pin-memory, persistence, prefetch and process-context
controls as joint training. Setup checks held-out membership metadata for
separation without iterating held-out trajectories.

```python
from pathlib import Path
from operatorbench.models import LSNO
from operatorbench.training.transport_pretraining import PretrainingData, TransportPretraining, make_pretrainer
from operatorbench.training.rollout_training import RolloutTraining, TrajectoryData, make_trainer

# `case` is a SourceCase from load_source_case. Seed Lightning before model creation.
run_dir = Path("runs/diffusion-lsno")
model = LSNO(history=case.history, channels_per_frame=case.layout.shape[-1],
             grid_size=case.layout.shape[1:3],
             static_channels=len(case.layout.static_channels))
pretraining = TransportPretraining(model, loss="relative_l2", learning_rate=0.001)
try:
    pretrainer = make_pretrainer(
        output_dir=run_dir / "pretrain", accelerator="gpu", devices=8,
        strategy="ddp", joint_epochs=500,
    )
    pretrainer.fit(
        pretraining,
        datamodule=PretrainingData(case, batch_size=4, workers=0, seed=17),
    )
finally:
    model = pretraining.joint_model()

joint = RolloutTraining(model, loss="relative_l2")
trainer = make_trainer(
    output_dir=run_dir / "joint", accelerator="gpu", devices=8,
    strategy="ddp", max_epochs=500,
)
trainer.fit(joint, datamodule=TrajectoryData(case, batch_size=4, workers=0, seed=17))
```

Use this inside a script's `main` function, as in the joint-training example.
Pretraining uses Adam with no weight decay, scheduler or gradient clipping. Its
objective is one-step `relative_l2` or `mse`, plus the model's weighted velocity
penalty. The default is one tenth of `joint_epochs`, at least one; set
`pretrain_epochs` explicitly to override it. Metrics and the latest checkpoint
are saved under the pretraining output directory. Use separate directories for
the two stages. Pretraining can resume with `ckpt_path` passed to `fit`, using
the same model, data and settings. Dynamic histories and targets use the run's
saved train-only scales. Optional static fields condition transport unchanged;
they are neither normalized nor forecast targets.

The stage modifies the supplied model in place. `joint_model()` restores the
core's original trainability, turns off warp-only mode, and returns the model.
Joint training starts its own optimizer. Uneven training window counts repeat
the seeded order's prefix to give each rank equal work, retaining every original
window. Batch size is per rank. For 1,024 trajectories and the settings above, there are 40,960
windows and 1,280 updates per pretraining epoch across eight ranks.

## Rollout and losses

```python
from operatorbench.training.rollout import rollout
from operatorbench.training.losses import rollout_loss
from operatorbench.training.metrics import relative_l2_full, relative_l2_per_step

# context: (batch, history, height, width, channel)
# targets: (batch, forecast_steps, height, width, channel)
# This example uses an LSNO model for joint training.
result = rollout(model, context, targets.shape[1], checkpoint_steps=True)
loss = rollout_loss(result, targets, "relative_l2", alignment_weight=model.w_align)
print(loss.task, loss.alignment, loss.velocity)  # one value per forecast step
loss.total.backward()  # sum of all components over the forecast steps

# Evaluation metrics for the complete forecast and for each step.
full_error = relative_l2_full(result.predictions, targets)
step_errors = relative_l2_per_step(result.predictions, targets)
```

`rollout` feeds each prediction into the next history without detaching it. It
accepts FNO, SNO and LSNO models. It does not switch model mode or gradient
tracking: call `model.eval()` and use `torch.no_grad()` for evaluation.
Checkpointing is optional and saves activations by recomputing model steps.

`rollout_loss` accepts `relative_l2` or `mse`. Relative L2 averages each
sample's error-to-target norm ratio across the batch; MSE averages squared error
across the batch and field. It returns each step's task loss, weighted alignment
loss and already-weighted velocity penalty. The total sums these terms over
steps. For LSNO joint training, pass the model's `w_align`; for FNO, SNO and
transport-only pretraining, use the default alignment weight of zero. The LSNO
model applies `w_v` to its velocity penalty before returning it.

`step_loss(prediction, target, kind)` calculates the same objective for a single
frame, with tensors in `(batch, channel, height, width)` order. Relative L2
raises an error for zero target norms. Per-step relative L2 is shared by training and evaluation. The full relative L2
evaluation metric is calculated across the entire forecast for each trajectory,
so it is not the same reduction as the sum of per-step training losses.

## Metrics

```python
from operatorbench.training.metrics import (
    l1_error, l2_error, relative_l2_full, relative_l2_per_step,
    energy_spectrum,
)
```

Errors accept PyTorch tensors with shape `(trajectory, time, height, width,
variable)`. Prediction and reference must have the same shape, dtype and device.
They must be nonempty and finite, with `float32` or `float64` dtype. Returned
tensors stay on the same device and retain gradients.

| Function | Result |
| --- | --- |
| `l1_error(prediction, reference)` | L1 norm of each whole trajectory, averaged over trajectories. |
| `l2_error(prediction, reference)` | L2 norm of each whole trajectory, averaged over trajectories. |
| `relative_l2_full(prediction, reference)` | L2 error divided by reference L2 for each whole trajectory, averaged over trajectories. |
| `relative_l2_per_step(prediction, reference)` | The same ratio computed separately for each frame, averaged over trajectories. Returns one value per time step. |
| `energy_spectrum(fields)` | Mean scalar-field power in each radial frequency shell. Accepts `(trajectory, height, width)`. |

L1 and L2 are discrete norms, not MAE or RMSE; they have no grid-spacing
factor. Relative metrics raise `ValueError` if any denominator is zero, including
an exact zero prediction and reference. They do not add an arbitrary epsilon.

The spectrum uses a forward-normalized 2D FFT and sums squared amplitudes in
shells of rounded integer wavenumber. It includes corner and Nyquist modes, so
the sum of all shells equals the mean squared field amplitude up to FFT
roundoff. It is a **field-power spectrum**: physical kinetic energy may require
converting the field to velocity and multiplying by one half. Radial bins use
cycles per domain along each axis; equal physical domain lengths are needed to
interpret them as isotropic physical wavenumbers.

The relative reductions match LSNO-bench when their denominators are nonzero.
The reference does not define zero-reference ratios, which can produce NaN or
infinity. Its spectrum returns only shells `0` through `N//2 - 1`, omitting
represented high-frequency power, assumes square fields, and constructs shell
indices on the CPU. This implementation reports every shell and supports
rectangular fields and device-local indices. Its shared shells match the
reference on square CPU inputs. L1 and L2 are additional, explicitly defined
metrics; they do not have corresponding implementations in that reference's
metrics module.

See [the test guide](tests/README.md) and [test catalog](tests/CASES.md) for
what has been checked. CUDA remains unverified when no GPU is available.
