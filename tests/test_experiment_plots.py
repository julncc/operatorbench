"""Check figures made from experiment metrics."""

import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from operatorbench.visualization.experiment_plots import plot_loss_curves


class ExperimentPlotTests(unittest.TestCase):
    def test_loss_curves_use_per_step_and_full_rollout_metrics(self):
        """This test aims to verify that plot_loss_curves displays the recorded metrics.

        Test ID: EP01
        Given: Train and validation per-step losses and a full-rollout validation metric.
        When: Plot the curves.
        Expect: The first panel shows both per-step losses in epoch order and the
            second shows the full-rollout metric.
        Why: Different reductions must not be presented as the same quantity.
        """
        series = {
            "train/task_per_step": {2: 0.4, 1: 0.5},
            "val/task_per_step": {1: 0.6, 2: 0.3},
            "val/relative_l2_full": {1: 0.7, 2: 0.2},
        }
        figure, axes = plot_loss_curves(series, "mse")
        self.addCleanup(plt.close, figure)
        self.assertEqual(list(axes[0].lines[0].get_xdata()), [1, 2])
        self.assertEqual(list(axes[0].lines[0].get_ydata()), [0.5, 0.4])
        self.assertEqual(list(axes[0].lines[1].get_ydata()), [0.6, 0.3])
        self.assertEqual(list(axes[1].lines[0].get_ydata()), [0.7, 0.2])
        self.assertEqual(axes[0].get_ylabel(), "mse")
