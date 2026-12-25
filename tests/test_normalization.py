"""Check training-fitted scaling of trajectory channels."""

import unittest

import torch

from operatorbench.data.normalization import denormalize, fit_max_abs, normalize


class NormalizationTests(unittest.TestCase):
    def setUp(self):
        self.training = torch.tensor(
            [[[[[-2.0, 4.0], [1.0, -8.0]]], [[[3.0, 2.0], [0.0, 0.0]]]]]
        )

    def test_fit_max_abs_uses_each_training_channel(self):
        """This test aims to verify that fit_max_abs finds a maximum per channel.

        Test ID: N01
        Given: Training trajectories whose two channels reach absolute values three and eight.
        When: Fit the scale.
        Expect: The scales are three and eight in channel order.
        Why: Distinct physical channels can have different units and magnitudes.
        """
        torch.testing.assert_close(fit_max_abs(self.training), torch.tensor([3.0, 8.0]))

    def test_fit_max_abs_checks_every_training_trajectory(self):
        """This test aims to verify that fit_max_abs uses all training trajectories.

        Test ID: N15
        Given: Two training trajectories whose largest channel values are in different records.
        When: Fit the scales.
        Expect: Each channel scale is the largest value across both records.
        Why: Fitting one trajectory at a time must not omit later training samples.
        """
        later = self.training.clone()
        later[0, 0, 0, 0, 0] = 20
        fields = torch.cat((self.training, later), dim=0)
        torch.testing.assert_close(fit_max_abs(fields), torch.tensor([20.0, 8.0]))

    def test_normalize_uses_the_supplied_training_scale(self):
        """This test aims to verify that normalize divides by the supplied scales.

        Test ID: N02
        Given: Two channels with values six and minus four and scales three and eight.
        When: Normalize the fields.
        Expect: The normalized values are two and minus one half.
        Why: Validation data must use the training scale rather than refitting.
        """
        values = torch.tensor([[[[[6.0, -4.0]]]]])
        actual = normalize(values, torch.tensor([3.0, 8.0]))
        torch.testing.assert_close(actual, torch.tensor([[[[[2.0, -0.5]]]]]))

    def test_denormalize_restores_original_values(self):
        """This test aims to verify that denormalize restores the original units.

        Test ID: N03
        Given: Training fields normalized using their fitted scales.
        When: Multiply them by the same scales.
        Expect: The recovered tensor equals the original fields.
        Why: Evaluation and plots must be expressible in physical units.
        """
        scale = fit_max_abs(self.training)
        torch.testing.assert_close(
            denormalize(normalize(self.training, scale), scale), self.training
        )

    def test_fit_rejects_zero_training_channel(self):
        """This test aims to verify that fit_max_abs rejects an all-zero training channel.

        Test ID: N04
        Given: A training trajectory containing only zero in its single channel.
        When: Fit the channel scale.
        Expect: A ValueError reports that the maximum absolute value must be nonzero.
        Why: A zero divisor cannot define a reversible scaling.
        """
        with self.assertRaisesRegex(ValueError, "nonzero"):
            fit_max_abs(torch.zeros(1, 1, 2, 2, 1))

    def test_fit_rejects_nonfinite_training_values(self):
        """This test aims to verify that fit_max_abs rejects nonfinite training values.

        Test ID: N05
        Given: A training trajectory containing a NaN.
        When: Fit the scale.
        Expect: A ValueError reports the nonfinite trajectories.
        Why: Invalid data must not produce an invalid normalization scale.
        """
        self.training[0, 0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            fit_max_abs(self.training)

    def test_normalize_rejects_wrong_channel_count(self):
        """This test aims to verify that normalize requires one scale per channel.

        Test ID: N06
        Given: Two-channel fields and a scale containing one value.
        When: Normalize the fields.
        Expect: A ValueError identifies the channel count mismatch.
        Why: Broadcasting one channel's scale to another would change its meaning.
        """
        with self.assertRaisesRegex(ValueError, "one value per channel"):
            normalize(self.training, torch.tensor([3.0]))

    def test_normalize_rejects_nonpositive_scale(self):
        """This test aims to verify that normalize rejects nonpositive scales.

        Test ID: N07
        Given: Scales zero or minus one for a channel.
        When: Normalize the fields.
        Expect: A ValueError reports that scales must be positive.
        Why: A fitted maximum absolute value must be a positive divisor.
        """
        for value in (0.0, -1.0):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "positive"),
            ):
                normalize(self.training, torch.tensor([3.0, value]))

    def test_normalization_does_not_change_input(self):
        """This test aims to verify that normalize does not modify its input.

        Test ID: N08
        Given: Saved training fields and their fitted scales.
        When: Normalize the fields.
        Expect: The original tensor is unchanged.
        Why: Shared physical data must remain available for other uses.
        """
        original = self.training.clone()
        normalize(self.training, fit_max_abs(self.training))
        torch.testing.assert_close(self.training, original)

    def test_fit_requires_trajectory_layout(self):
        """This test aims to verify that fit_max_abs requires five trajectory axes.

        Test ID: N09
        Given: A tensor with four axes.
        When: Fit a scale.
        Expect: A ValueError reports the required five axes.
        Why: Channel-wise scales require an unambiguous layout.
        """
        with self.assertRaisesRegex(ValueError, "five nonempty axes"):
            fit_max_abs(torch.ones(2, 3, 4, 5))

    def test_normalize_rejects_float_overflow(self):
        """This test aims to verify that normalize reports an overflowing result.

        Test ID: N10
        Given: A finite float32 value and a very small positive float32 scale.
        When: Normalize the value.
        Expect: A ValueError reports a nonfinite normalized trajectory.
        Why: A valid input and scale can still produce an invalid division result.
        """
        values = torch.full((1, 1, 1, 1, 1), 1e30)
        with self.assertRaisesRegex(ValueError, "normalized trajectories.*finite"):
            normalize(values, torch.tensor([1e-30]))

    def test_denormalize_rejects_float_overflow(self):
        """This test aims to verify that denormalize reports an overflowing result.

        Test ID: N11
        Given: A finite float32 prediction and a large positive float32 scale.
        When: Restore physical units.
        Expect: A ValueError reports a nonfinite denormalized trajectory.
        Why: A prediction must not silently become infinite in physical units.
        """
        values = torch.full((1, 1, 1, 1, 1), 1e30)
        with self.assertRaisesRegex(ValueError, "denormalized trajectories.*finite"):
            denormalize(values, torch.tensor([1e30]))

    def test_normalize_rejects_nonfinite_scale(self):
        """This test aims to verify that normalize rejects a nonfinite scale.

        Test ID: N12
        Given: Two-channel trajectories and an infinite scale for one channel.
        When: Normalize the fields.
        Expect: A ValueError reports the invalid scale.
        Why: An invalid fitted statistic must not silently turn data into zeros.
        """
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            normalize(self.training, torch.tensor([3.0, float("inf")]))

    def test_normalize_requires_matching_dtype(self):
        """This test aims to verify that normalize requires scales with the data dtype.

        Test ID: N13
        Given: Float32 trajectories and float64 scales.
        When: Normalize the trajectories.
        Expect: A ValueError reports the dtype mismatch.
        Why: Unexpected dtype promotion can alter model inputs and memory use.
        """
        with self.assertRaisesRegex(ValueError, "same dtype and device"):
            normalize(self.training, torch.tensor([3.0, 8.0], dtype=torch.float64))

    def test_training_values_are_within_minus_one_and_one(self):
        """This test aims to verify that fitted scales bound the training fields.

        Test ID: N14
        Given: Finite training trajectories with nonzero channels.
        When: Normalize them with scales fitted from those trajectories.
        Expect: The absolute value of every normalized training entry is at most one.
        Why: The training inputs should have the intended maximum magnitude.
        """
        values = normalize(self.training, fit_max_abs(self.training))
        self.assertLessEqual(float(values.abs().max()), 1.0)
