# Operatorbench

Operatorbench provides neural-operator models and training using Datum data.
The standard FNO baseline, SNO,
LSNO, metrics, generated-data loading, transport pretraining and Lightning
joint-rollout training, unified configuration and a single-node-per-case
experiment runner are implemented.

## Run the experiments

The [all-experiments configuration](examples/all_experiments.json) contains
16 generated problem cases. Each case trains LSNO, SNO and FNO on all five
folds by default. Run every case, in configuration order, with:

```sh
MPLBACKEND=Agg python -m operatorbench.runner operatorbench/examples/all_experiments.json
```

The cases run sequentially on the allocated node. To distribute them across a
SLURM array, use indices `0-15` and pass `"$SLURM_ARRAY_TASK_ID"` as the final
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
| 15 | forced_navier_stokes |

Each case has 1,280 independent trajectories, 50 observations and five group
folds. One fold has 768 training, 256 validation and 256 test trajectories.
Observations are spaced by 0.01 except for forced Navier–Stokes, which saves
times 1 through 50. Its output grid is 64×64; the solve grid is 256×256. The
remaining grids are 128×128 except for the two ridge cases, which require
256×256. The wave cases have two channels. Training, validation and testing
currently use the same grid; this configuration does not perform resolution
transfer. The raw trajectory collections occupy about 91 GiB in total;
check available storage and host memory before launching the full array.
The configuration includes the generated variants currently implemented;
multi-orientation diffusion and external datasets are not included. Forced
Navier–Stokes uses 500,000 numerical steps per trajectory, or 640 million steps
for the configured population, so its generation can take substantial time.

The campaign selects `"training": {"loss": "mse", ...}`. Set `loss` to
`"relative_l2"` to use the relative objective instead. The choice applies to
both transport pretraining and joint training. LSNO's configured alignment
and velocity terms remain active; validation and checkpoint selection still
use full-rollout relative L2. The `history-10-mse-maxabs` run name separates this
diagnostic from earlier runs while allowing the same saved data to be reused.

`data.root` sets the common directory for all cases; a relative root is resolved
against the configuration file. Each case's data and results live under a
subdirectory named after the case. Set `data.root` to an absolute path to use a
different filesystem. The full array trains 16 cases × 5 folds × 3 models, or
240 model runs.

For a single-case example, run:

```sh
MPLBACKEND=Agg python -m operatorbench.runner operatorbench/examples/all_experiments.json 15
```

The optional final argument is the **zero-based index** into `data.cases`;
without it the runner processes every case. The selected case is recorded in
each saved configuration. The runner generates the Datum preparation if needed, then
trains the selected models for each selected fold. The default order is LSNO,
SNO, FNO, on each fold in `data.folds`. After all configured models finish a
fold, the runner makes that fold's multi-model comparison before starting the
next fold. LSNO uses transport pretraining when enabled.
Progress messages identify the problem, fold and model, along with data
generation or loading, checkpoints, training, testing and plot destinations.
Fresh starts and resumes without checkpoints state whether training starts from
scratch or uses pretrained transport weights.
The example requests eight GPUs, 52 generation workers (`data.workers`) and
four loading workers (`execution.workers`) per training process. On eight GPUs,
that means 32 loading workers. Generation and training are separate stages.
Batch size is per GPU or CPU worker. The train, validation
and test trajectory counts must each be divisible by the number of devices;
the runner checks this before starting training.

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
The shared filesystem must support advisory file locks. Coordinators lock each
preparation during generation and prevent simultaneous updates to a run. Run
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
runner accepts an earlier configuration layout when its resolved models, data,
folds and training settings match the current request. It checks saved settings and preparation
files before resuming; Datum checks trajectory arrays when loading them.
Optional `--datum-revision` and `--operatorbench-revision` arguments record
explicit source revisions; omitted revisions remain unknown.

Joint training uses no joint checkpoint for a new run. With `--resume`, it
checks only that model and fold's `checkpoints/last.ckpt`; if absent, joint
training starts without a joint checkpoint. Transport pretraining uses only
the same run's `pretraining/checkpoints/last.ckpt`. Evaluation uses the
selected checkpoint in the same run. Checkpoint links must resolve within the
appropriate stage's checkpoint directory. The worker logs the selected resume
paths. A checkpoint copied into that directory cannot be identified as belonging
to a different run from its path alone.

Training and pretraining metrics are saved as CSV files in each stage's
`metrics/` folder. Each trained model also saves `plots/loss.png`: one panel
compares train and validation prediction losses per step, and another shows
validation full-rollout relative L2. An expanded evaluation report is not yet
generated. Eight-GPU and multi-node SLURM execution have not been tested here.

Each local worker loads all three data roles into host memory. For 1,280
single-channel trajectories of 50 frames at 128×128, the field arrays alone
take about 3.9 GiB per worker, or about 31 GiB for eight workers, before
loading and model overhead. Make sure each job has sufficient host memory.

## Data scaling

The standalone functions in `operatorbench.normalization` fit a per-channel
maximum absolute value from training trajectories and apply or reverse that
scale. They preserve zero and do not clip validation or test values. An all-zero
training channel is rejected because its fitted scale would be zero.

`RolloutTraining` accepts an explicit `normalization_scale` tensor. It uses
that scale for training and loss calculations, restores validation and test
predictions to physical units for relative L2, and includes the scale in its
checkpoint state. The caller must supply scales fitted on the selected fold's
training trajectories.

Set `training.normalization` to `"max_abs"` to enable scaling or `"none"` to
use physical values directly. If omitted, it is `"none"`. The example enables
max-absolute scaling. Each
run fits scales using only its fold's training trajectories and saves them in
`normalization.json` with the fold, frame count and training record IDs. The
saved statistics are checked on resume and must match each checkpoint's scales.
Pretraining and joint training use the same scale. Validation and test relative
L2 and prediction plots use physical units; the per-step training and validation
losses use normalized units. Datum's saved fields remain in physical units.
Stage messages show the per-channel scales when fields are normalized or
predictions are restored to physical units, including for saved plots and
multi-model comparisons.

## Rollout images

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

## Experiment configuration

The `models` object selects the models and their order. Set `data.folds` to
choose the saved folds and `visualization.trajectories_per_role` to choose
the number of train and validation examples plotted for each model. For example:

```json
"models": {
  "lsno": {"shears": "auto", "core_width": 10},
  "fno": {"hidden_channels": 20, "n_modes": [24, 22]}
}
```

The runner obtains history, channel count and grid size from the rollout and
selected case, and saves each model's resolved settings with its run. Omitted
architecture parameters use the model's defaults.

For LSNO and SNO, `"shears": "auto"` chooses `[1, 1, 2, 2, 4, 4]` for
training grids up to 128 and `[1, 1, 2, 2, 4, 4, 8]` for larger grids. Supply
a list instead to choose the schedule explicitly. The comparison resolves the
automatic choice separately for each case. Constructor values are checked when
the models are built.

For LSNO, `"warp_sigma": "auto"` uses the grid-dependent default smoothing;
set a positive number to choose it explicitly in training-grid pixels.

```python
from operatorbench.experiment_config import load_comparison

settings = load_comparison("operatorbench/examples/all_experiments.json")
print(settings["experiment"]["data"]["cases"][0]["path"])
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
The unified file is not accepted directly by the standalone `load_case` or
`load_model` APIs. The runner connects its sections to those components.

## Experiment files

After loading and validating a Datum preparation, create a run beside its data:

```python
from operatorbench.experiment_files import (
    create_pretraining, create_run, save_result, set_status, verify_run,
)

# settings comes from load_experiment; the selected preparation is already loaded.
architecture = {"model": settings["model"]["model"],
                "parameters": settings["model"]["parameters"]}
run = create_run(settings, architecture=architecture, source_revisions=None)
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

The created directory contains `config.json`, `architecture.json` and
`run.json`. The architecture is supplied by the caller; this module does not
inspect the model. `run.json` records the case, fold, training seed, package
versions, supplied source revisions and SHA-256 hashes of Datum's preparation,
split and manifest files. Unknown revisions and unavailable package versions
are `null`. Creating an existing run or result fails without overwriting it.

The caller sets status to `running`, then `completed` after saving a nonempty
result, or `failed` if the stage fails. A failed or interrupted running stage
can be marked running again. Only one process should update a run. JSON files
are published as complete files; an interrupted creation can leave an
incomplete run directory that must be inspected manually.

Before resuming, call `verify_run(run, settings)` and load the Datum
preparation. The check detects changes to the saved configuration,
architecture, preparation and split files. It does not independently verify
trajectory arrays, the checkpoint, source revision or dependency compatibility.
The recorded preparation path is absolute, so moving the data requires a new
run until relocation is supported. The runner coordinates this check and
distributed writes. An expanded evaluation report remains separate work.

## Model configuration

Create a model from a JSON file using the settings in
[model.json](examples/model.json):

```python
from operatorbench.model_config import load_model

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
at each frequency. For each window ψ, let P = ψ². The four basis terms are P,
P times a standardized log-radius offset, P times a standardized angle offset,
and P times an imaginary directional frequency. They are fixed tensors, not
learned weights.

The default shear schedule is `(1, 1, 2, 2, 4, 4)` through reference size 128;
larger reference grids use `(1, 1, 2, 2, 4, 4, 8)`. Pass `shears` to select
another schedule. The training grid determines the schedule and statistics
used for a different evaluation grid. On a different grid, the construction
keeps only frequencies strictly below the reference Nyquist limits. Both grids
represent the same periodic domain.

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

Inputs and outputs are float32 tensors with shape `(batch, channels, size,
size)`. The saved state includes the training reference size and shear schedule;
loading rejects a different reference or schedule. Fixed basis buffers move with
the layer and are rebuilt for each grid. The layer can be used inside a Lightning
model.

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

`grid_size` is the even, square grid used by the model. `train_grid_size`
defaults to `grid_size`, and `shears` selects the shearlet schedule. To use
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
periodic transport map from the whole history, samples each input channel with
bicubic interpolation, and adds an SNO correction to the transported latest
frame. The shearlet core receives periodic coordinates; its final projection
starts at zero. The default core has four blocks of width 10 and the warp has
two flows.

`auxiliary["reg"]` is `w_v` times the sum of the mean squared velocities. The
alignment coefficient `w_align` is stored on the model for the training loop;
the model does not compute an alignment loss because it does not receive a
target. Transport-only pretraining uses the velocity penalty without alignment.

`grid_size` is the grid used by the model instance, including during
training. `train_grid_size` defaults to the same value. To evaluate weights
trained at 64×64 on a 128×128 grid:

```python
fine_model = LSNO(history=10, channels_per_frame=1,
                  grid_size=128, train_grid_size=64)
fine_model.load_state_dict(model.state_dict())
```

Keep the other settings the same. Both grids must describe the same periodic
domain; the shearlet training-grid settings are checked on load. An explicit
`warp_sigma` is specified in training-grid pixels and scaled for the current
grid. The default is `4 * grid_size / 256` pixels.

## Stream-function warp

`StreamWarp` predicts periodic stream functions, converts them into velocity
fields and composes their maps using scaling and squaring. Its stream predictor
learns separate complex weights for positive and negative Fourier frequencies.
The last projection starts at
zero, so the initial map is the identity.

```python
import torch
from operatorbench.layers import StreamWarp, periodic_sample

warp = StreamWarp(in_channels=10, flows=2, modes=8, sigma=1.0)
history = torch.randn(2, 10, 64, 64)
mapping, velocities = warp(history)
transported = periodic_sample(history, mapping, mode="bicubic")
```

The map has shape `(batch, height, width, 2)` with coordinates ordered `(x, y)`;
each velocity has shape `(batch, 2, height, width)`. Coordinates use
align-corners spacing: one horizontal pixel is `2/(width-1)` and a complete
periodic wrap is `2*width/(width-1)`. Inputs must be float32, and both axes
must fit the requested Fourier modes and the Gaussian
padding. `sigma` is measured in pixels. The velocity is discretely
divergence-free, but interpolation does not guarantee an exactly
volume-preserving or invertible map.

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

Edit [experiment.json](examples/experiment.json) to choose problems, generation
settings, the split and the rollout interval. For each case, `source.problem`
selects the Datum problem and `source.parameters` sets its parameters, including
`N`, `T`, `dt` and problem-specific values where applicable. `n_records` is the
number of generated trajectories. `workers` controls generation; `fold` selects
one saved zero-based fold.

```python
from operatorbench.data import load_case

case = load_case("operatorbench/examples/experiment.json", "diffusion")
train = case.train.trajectories
context = train[:, :case.history]
targets = train[:, case.history:]
print(context.shape, targets.shape)
print(case.val.trajectories.shape, case.test.trajectories.shape)
```

`rollout.frames` selects the first frames of each trajectory, and
`rollout.history` sets how many are context. Every remaining selected frame is
a consecutive forecast target. For example, history 10 and frames 50 give 10
context frames and 40 forecast frames per trajectory. The requested frame count
must not exceed the available frames. This selection applies to every role.

Paths are relative to the configuration file. A missing case is generated and
saved with Datum; an existing one is verified and reused only when its source
and split match. Group K-fold and repeated holdout split whole scientific groups
before any trajectory is sliced. Source, record and group IDs and selected
observation times are retained.

Each role contains float32 trajectories in `(trajectory, time, x, y, channel)`
order. The loader requires matching shapes, channels, units and coordinates
across records. It loads all roles into memory on one spatial grid. Normalization
is not implemented.
This loader reads its own data and rollout configuration. The unified experiment
configuration is available separately and is not yet wired into this loader.

If using multiple generation workers from a Python script, call `load_case`
inside `if __name__ == "__main__":` so spawned processes do not repeat the call.

The example requests 1,280 independent trajectories in ten group folds. Each
fold has 1,024 training, 128 validation and 128 test trajectories. It selects
50 frames, with 10 context frames and 40 targets. The full dataset is loaded
into memory; at 128×128 with one float32 channel it contains about 4.2 GB of
field values, before generation and loading overhead.

### Trajectory batches

```python
from operatorbench.batches import make_loaders

loaders = make_loaders(case, batch_size=20, workers=0, seed=17)
for epoch in range(500):
    loaders.set_epoch(epoch)
    for context, targets in loaders.train:
        pass  # consume the batch in a training loop
```

`batch_size` is per rank. Training shuffles whole trajectories each epoch;
validation and test use saved order. Call `set_epoch` before each training epoch
to change the seeded permutation. Each batch retains all forecast frames, and a
final partial batch is kept. Generation workers (`data.workers` in JSON) and
loading workers (`workers` above) are separate settings.

For distributed use, each process passes the same `world_size`, seed and epoch,
and its own zero-based `rank`. Every role's trajectory count must be divisible
by `world_size`; otherwise the loader raises an error instead of repeating or
dropping samples. The global batch size is `batch_size * world_size` for a
full batch. Lightning keeps these samplers and advances the training epoch automatically.
Loader sampler tests do not establish multi-GPU training.

## Lightning joint training

The training module requires Lightning 2.6, available through the
`operatorbench[training]` extra. The following is a Python script example:

```python
import lightning.pytorch as pl
from operatorbench.data import load_case
from operatorbench.model_config import load_model
from operatorbench.training import RolloutTraining, TrajectoryData, make_trainer


def main():
    pl.seed_everything(17, workers=True)
    case = load_case("operatorbench/examples/experiment.json", "diffusion")
    model = load_model("operatorbench/examples/model.json")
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

The module forecasts the whole target interval, sums the training loss over
steps and performs one update per batch. Defaults are Adam at learning rate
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
trajectories do not contribute windows or optimizer updates.

```python
from pathlib import Path
from operatorbench.models import LSNO
from operatorbench.pretraining import PretrainingData, TransportPretraining, make_pretrainer
from operatorbench.training import RolloutTraining, TrajectoryData, make_trainer

# `case` is a loaded Datum case. Seed Lightning before constructing the model.
run_dir = Path("runs/diffusion-lsno")
model = LSNO(history=case.history, channels_per_frame=case.train.trajectories.shape[-1],
             grid_size=case.train.trajectories.shape[2])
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
the same model, data and settings.

The stage modifies the supplied model in place. `joint_model()` restores the
core's original trainability, turns off warp-only mode, and returns the model.
Joint training starts its own optimizer. The number of training windows must be
divisible by the number of ranks; no windows are padded or dropped. Batch size
is per rank. For 1,024 trajectories and the settings above, there are 40,960
windows and 1,280 updates per pretraining epoch across eight ranks.

## Rollout and losses

```python
from operatorbench.losses import rollout, rollout_loss
from operatorbench.metrics import relative_l2_full, relative_l2_per_step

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
from operatorbench.metrics import (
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
