"""Check numerical and model fields in rollout comparison images."""

from io import BytesIO
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from operatorbench.visualization.rollout_plots import (
    plot_rollout_comparison,
    save_rollout_gif,
)


class RolloutPlotTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
        self.first = self.reference + 2
        self.second = self.reference - 3

    def plot(self, *args, **kwargs):
        figure, axes = plot_rollout_comparison(*args, **kwargs)
        self.addCleanup(plt.close, figure)
        return figure, axes

    def test_displays_numerical_fields_and_model_outputs(self):
        """This test aims to verify that the plotted fields match the supplied trajectories.

        Test ID: RP01
        Given: Three numerical fields and two model trajectories with known values.
        When: Plot the first and last forecast steps.
        Expect: Each row contains its supplied field at each selected step.
        Why: A comparison must show the actual numerical data and predictions.
        """
        _, axes = self.plot(
            self.reference, {"LSNO": self.first, "FNO": self.second}, frames=[0, 2]
        )
        for row, values in enumerate((self.reference, self.first, self.second)):
            for column, frame in enumerate((0, 2)):
                with self.subTest(row=row, frame=frame):
                    np.testing.assert_array_equal(
                        axes[row, column].images[0].get_array(), values[frame]
                    )

    def test_labels_steps_and_original_frames(self):
        """This test aims to verify that titles distinguish forecast steps from trajectory frames.

        Test ID: RP02
        Given: Forecast step indices zero and two starting at trajectory frame ten.
        When: Plot the selected fields.
        Expect: Their titles identify steps one and three and frames ten and twelve.
        Why: The initial history shifts the forecast relative to the original trajectory.
        """
        _, axes = self.plot(
            self.reference, {"LSNO": self.first}, frames=[0, 2], first_frame=10
        )
        self.assertIn("step 1\nframe 10", axes[0, 0].get_title())
        self.assertIn("step 3\nframe 12", axes[0, 1].get_title())

    def test_default_frames_are_first_middle_and_last(self):
        """This test aims to verify that the default plot samples the forecast duration.

        Test ID: RP03
        Given: A trajectory with five forecast steps.
        When: Plot without supplying frame indices.
        Expect: The figure shows indices zero, two and four.
        Why: The default view should show early, middle and late predictions.
        """
        reference = np.arange(20).reshape(5, 2, 2)
        _, axes = self.plot(reference, {"FNO": reference})
        for column, frame in enumerate((0, 2, 4)):
            with self.subTest(frame=frame):
                np.testing.assert_array_equal(
                    axes[0, column].images[0].get_array(), reference[frame]
                )

    def test_short_trajectory_has_no_repeated_default_frames(self):
        """This test aims to verify that default frames do not repeat for a short forecast.

        Test ID: RP04
        Given: A trajectory with two forecast steps.
        When: Plot without supplying frame indices.
        Expect: The figure has two field columns.
        Why: Repeating a field would imply more forecast times than exist.
        """
        _, axes = self.plot(self.reference[:2], {"FNO": self.first[:2]})
        self.assertEqual(axes.shape, (2, 2))

    def test_fields_share_one_color_scale(self):
        """This test aims to verify that numerical and predicted fields share their color scale.

        Test ID: RP05
        Given: Numerical fields and predictions with different minimum and maximum values.
        When: Plot one forecast step.
        Expect: Every field uses the minimum and maximum across the displayed fields.
        Why: Equal colors must represent equal values across models.
        """
        _, axes = self.plot(
            self.reference, {"LSNO": self.first, "FNO": self.second}, frames=[0]
        )
        for axis in axes[:, 0]:
            with self.subTest(row=axis.get_ylabel()):
                self.assertEqual(axis.images[0].get_clim(), (-3.0, 9.0))

    def test_error_panels_show_signed_prediction_minus_reference(self):
        """This test aims to verify that error panels show prediction minus numerical solution.

        Test ID: RP06
        Given: Two predictions offset by plus two and minus three.
        When: Plot errors for one forecast step.
        Expect: Their panels contain plus two and minus three respectively.
        Why: The error sign must be consistent between compared models.
        """
        _, axes = self.plot(
            self.reference,
            {"LSNO": self.first, "FNO": self.second},
            frames=[1],
            show_error=True,
        )
        np.testing.assert_array_equal(
            axes[1, 1].images[0].get_array(), np.full((2, 4), 2)
        )
        np.testing.assert_array_equal(
            axes[2, 1].images[0].get_array(), np.full((2, 4), -3)
        )

    def test_error_panels_share_symmetric_color_scale(self):
        """This test aims to verify that all error panels share a symmetric color scale.

        Test ID: RP07
        Given: Two predictions with errors of plus two and minus three.
        When: Plot both errors.
        Expect: Both panels use limits minus three and plus three.
        Why: Error colors must be comparable across models and signs.
        """
        _, axes = self.plot(
            self.reference,
            {"LSNO": self.first, "FNO": self.second},
            frames=[0],
            show_error=True,
        )
        self.assertEqual(axes[1, 1].images[0].get_clim(), (-3.0, 3.0))
        self.assertEqual(axes[2, 1].images[0].get_clim(), (-3.0, 3.0))

    def test_rejects_mismatched_trajectory_shape(self):
        """This test aims to verify that predictions must match the numerical trajectory shape.

        Test ID: RP08
        Given: Three numerical frames and two predicted frames.
        When: Plot the trajectories.
        Expect: A ValueError identifies the mismatched prediction.
        Why: Fields from different times or grids must not be compared silently.
        """
        with self.assertRaisesRegex(ValueError, "prediction 'FNO'.*shape"):
            self.plot(self.reference, {"FNO": self.first[:2]})

    def test_rejects_nonfinite_values(self):
        """This test aims to verify that nonfinite fields cannot be plotted as valid data.

        Test ID: RP09
        Given: A prediction containing a NaN.
        When: Plot the trajectory.
        Expect: A ValueError identifies the prediction's nonfinite values.
        Why: Missing numerical values can hide a failed forecast.
        """
        self.first[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "prediction 'FNO'.*finite"):
            self.plot(self.reference, {"FNO": self.first})

    def test_rejects_out_of_range_frame(self):
        """This test aims to verify that frame indices must lie within the forecast.

        Test ID: RP10
        Given: A three-step forecast and requested index three.
        When: Plot the selected index.
        Expect: A ValueError identifies the invalid frame.
        Why: A plot must not silently substitute another forecast time.
        """
        with self.assertRaisesRegex(ValueError, "frames"):
            self.plot(self.reference, {"FNO": self.first}, frames=[3])

    def test_rejects_empty_predictions(self):
        """This test aims to verify that at least one named prediction is required.

        Test ID: RP11
        Given: A numerical trajectory and an empty prediction mapping.
        When: Plot the comparison.
        Expect: A ValueError identifies the missing predictions.
        Why: This figure is intended to compare numerical and model outputs.
        """
        with self.assertRaisesRegex(ValueError, "predictions"):
            self.plot(self.reference, {})

    def test_figure_can_be_saved(self):
        """This test aims to verify that a comparison figure can be saved as a PNG.

        Test ID: RP12
        Given: A numerical trajectory and one model prediction.
        When: Save the comparison figure to a PNG buffer.
        Expect: The output has a PNG signature.
        Why: The experiment runner needs a durable image artifact.
        """
        figure, _ = self.plot(self.reference, {"FNO": self.first})
        buffer = BytesIO()
        figure.savefig(buffer, format="png")
        self.assertTrue(buffer.getvalue().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_rows_identify_numerical_data_and_models(self):
        """This test aims to verify that each row identifies the fields it contains.

        Test ID: RP13
        Given: Numerical data and predictions named LSNO and FNO in that order.
        When: Plot the comparison.
        Expect: The row labels are Numerical solution, LSNO and FNO.
        Why: Readers need to identify the model represented by each row.
        """
        _, axes = self.plot(self.reference, {"LSNO": self.first, "FNO": self.second})
        self.assertEqual(
            [axis.get_ylabel() for axis in axes[:, 0]],
            ["Numerical solution", "LSNO", "FNO"],
        )

    def test_zero_error_uses_a_symmetric_scale(self):
        """This test aims to verify that identical predictions have a usable error scale.

        Test ID: RP14
        Given: A prediction equal to the numerical trajectory.
        When: Plot its errors.
        Expect: The zero-valued errors use symmetric limits minus one and plus one.
        Why: A zero error range must not produce a degenerate color scale.
        """
        _, axes = self.plot(
            self.reference, {"FNO": self.reference}, frames=[0], show_error=True
        )
        self.assertEqual(axes[1, 1].images[0].get_clim(), (-1.0, 1.0))

    def test_rejects_overflow_in_error(self):
        """This test aims to verify that an unrepresentable error is reported.

        Test ID: RP15
        Given: Opposite finite float64 fields near the largest representable value.
        When: Plot the difference between prediction and numerical data.
        Expect: A ValueError identifies the nonfinite error.
        Why: An overflow must not be displayed as a valid error field.
        """
        reference = np.full((1, 2, 2), -1e308)
        prediction = np.full((1, 2, 2), 1e308)
        with self.assertRaisesRegex(ValueError, "errors.*finite"):
            self.plot(reference, {"FNO": prediction}, show_error=True)

    def test_gif_rejects_overflow_in_error(self):
        """This test aims to verify that GIF errors cannot overflow silently.

        Test ID: RP16
        Given: Opposite finite float64 fields near the largest representable value.
        When: Save the predicted trajectory as a GIF.
        Expect: A ValueError reports the unrepresentable error.
        Why: Animated errors must be subject to the same checks as static plots.
        """
        reference = np.full((1, 2, 2), -1e308)
        prediction = np.full((1, 2, 2), 1e308)
        with self.assertRaisesRegex(ValueError, "errors.*finite"):
            save_rollout_gif(
                reference, prediction, "unused.gif", first_frame=0, model_name="FNO"
            )


if __name__ == "__main__":
    unittest.main()
