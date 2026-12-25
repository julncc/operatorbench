# Package structure

Each package owns one part of the experiment workflow. The root command modules
parse arguments and call the corresponding services.

```text
operatorbench/
  data/
    containers.py             Eager role and fold tensors
    data_config.py            Source, task and membership declarations
    trajectories.py           Record-to-trajectory adaptation and lazy access
    batches.py                Layout checks and eager/lazy loaders
    windows.py                Training-window views and seeded trajectory blocks
    normalization.py          Train-only channel scale calculations
    case_data.py              Generated/Well source assembly and replay
  models/
    model_config.py           Validated model construction
    fno.py, sno.py, lsno.py    Numerical architectures
  layers/                     Spectral bases, convolutions and transport
  training/
    rollout.py                Autoregressive model execution and feedback
    losses.py                 Training objectives and penalties
    metrics.py                Relative L2 and physical field metrics
    rollout_training.py       Joint Lightning training
    transport_pretraining.py  Training-window transport pretraining
  inference/
    prediction.py             Checkpoint restoration and physical forecasts
    saved_models.py           Saved model discovery and task compatibility
    evaluation_metrics.py     Shared forecast and final-frame statistics
    independent.py            Independent generated-data evaluation
    saved_comparison.py       Evaluation using saved test membership
  experiments/
    experiment_config.py      Configuration parsing and resolution
    experiment_files.py       Saved artifacts, hashes and run status
    runtime.py                Local processes, locks, paths and progress
    run_data.py               Source replay and persisted training scales
    run_models.py             Model/layout compatibility and stage checkpoints
    workers.py                Lightning worker stages
    execution.py              One model's preparation, training and test run
    comparisons.py            Case/fold/model campaign scheduling
    inspection.py             Saved-run and comparison figure orchestration
  visualization/              Rendering from supplied fields or statistics
  runner.py                   Experiment and inspection CLI
  evaluation.py               Independent evaluation CLI
  comparison.py               Saved-test comparison CLI
  utils.py                    Small shared I/O and validation functions
```

Data adaptation does not depend on models or Lightning. Models and numerical
layers do not depend on experiment orchestration. Training consumes data and
models; inference restores models and summarizes their physical-unit predictions.
Experiment services compose those operations and enforce saved membership,
normalization, locks and checkpoint ownership. Rendering has no dependency on
the experiment or inference services. The import graph has no cycles.

## Common entry points

```python
from operatorbench.data.case_data import load_source_case
from operatorbench.experiments.experiment_config import load_comparison, selected_case
from operatorbench.experiments.execution import run_experiment
from operatorbench.experiments.comparisons import run_comparison, run_all_comparisons
from operatorbench.experiments.inspection import plot_saved_run, plot_saved_comparisons
from operatorbench.inference.independent import evaluate
from operatorbench.inference.saved_comparison import compare
from operatorbench.models.model_config import build_model
from operatorbench.training.rollout import rollout
from operatorbench.training.losses import rollout_loss
```

The experiment and independent-evaluation commands keep their existing options:

```sh
python -m operatorbench.runner CONFIG [CASE_INDEX]
python -m operatorbench.evaluation --help
python -m operatorbench.comparison PROBLEM FOLD
```

Saved-test comparison previously lived under
`operatorbench.visualization.model_comparison`; its command is now
`operatorbench.comparison`. Other moved Python modules have no compatibility
wrappers. Update imports directly to the packages above. Configuration and saved
run schemas are unchanged.

## Shared behavior

`training.rollout` executes model steps; `training.losses` reduces their outputs.
`inference.prediction` applies saved dynamic scales, retains static conditioning
in its original units and restores predictions to physical units. Both evaluation
workflows use `inference.evaluation_metrics` for equal trajectory weighting and
population standard deviations. File hashing uses one streaming implementation.

Checkpoint selection retains two explicit policies. Experiment execution uses
its configured best or last checkpoint and verifies ownership. Saved model
discovery selects a best checkpoint when present and otherwise the last
checkpoint. These policies have different purposes and separate checks.
