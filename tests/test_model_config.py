"""Check model construction from explicit JSON settings."""

import json
from pathlib import Path
import tempfile
import unittest

from operatorbench.models.model_config import load_model
from operatorbench.models import FNO2d, LSNO, SNO


class ModelConfigTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "model.json"

    def write(self, value):
        self.path.write_text(json.dumps(value), encoding="utf-8")

    def test_fno_modes_are_read_from_json(self):
        """This test aims to verify that load_model uses the FNO modes in the JSON file.

        Test ID: MC01
        Given: An FNO configuration with n_modes [6, 4].
        When: Load the model.
        Expect: Its Fourier mode setting is [6, 4].
        Why: Changing the configuration must change the retained Fourier modes.
        """
        self.write(
            {
                "model": "fno",
                "parameters": {"in_channels": 2, "out_channels": 1, "n_modes": [6, 4]},
            }
        )
        model = load_model(self.path)
        self.assertIsInstance(model, FNO2d)
        self.assertEqual(tuple(model.n_modes), (6, 4))

    def test_sno_shears_are_read_from_json(self):
        """This test aims to verify that load_model uses the SNO shear schedule in JSON.

        Test ID: MC02
        Given: An SNO configuration with shears [1, 2].
        When: Load the model.
        Expect: Its shearlet convolutions use the schedule (1, 2).
        Why: The schedule determines the number and arrangement of shearlet bands.
        """
        self.write(
            {
                "model": "sno",
                "parameters": {
                    "history": 2,
                    "channels_per_frame": 1,
                    "grid_size": 8,
                    "shears": [1, 2],
                },
            }
        )
        model = load_model(self.path)
        self.assertIsInstance(model, SNO)
        self.assertTrue(all(conv.shears == (1, 2) for conv in model.fno_blocks.convs))

    def test_lsno_warp_modes_are_read_from_json(self):
        """This test aims to verify that load_model uses the LSNO warp modes in JSON.

        Test ID: MC03
        Given: An LSNO configuration with warp_modes 3.
        When: Load the model.
        Expect: Its warp Fourier layers use three modes.
        Why: The stream predictor's spectral resolution must be configurable.
        """
        self.write(
            {
                "model": "lsno",
                "parameters": {
                    "history": 2,
                    "channels_per_frame": 1,
                    "grid_size": 8,
                    "warp_modes": 3,
                },
            }
        )
        model = load_model(self.path)
        self.assertIsInstance(model, LSNO)
        self.assertEqual(model.warp.spec[0].modes, 3)

    def test_unknown_model_is_rejected(self):
        """This test aims to verify that load_model rejects an unknown model name.

        Test ID: MC04
        Given: A configuration naming an unsupported model.
        When: Load the model.
        Expect: A ValueError identifies the supported names.
        Why: A misspelled model name must not select a different architecture.
        """
        self.write({"model": "sfno", "parameters": {}})
        with self.assertRaisesRegex(ValueError, "fno, sno or lsno"):
            load_model(self.path)

    def test_duplicate_keys_are_rejected(self):
        """This test aims to verify that load_model rejects duplicate JSON keys.

        Test ID: MC05
        Given: A configuration with two model keys.
        When: Load the model.
        Expect: A ValueError names the duplicate key.
        Why: Silently choosing one value could run the wrong experiment.
        """
        self.path.write_text(
            '{"model":"fno", "model":"sno", "parameters":{}}', encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "duplicate JSON key: 'model'"):
            load_model(self.path)

    def test_unknown_top_level_key_is_rejected(self):
        """This test aims to verify that load_model rejects unknown configuration keys.

        Test ID: MC06
        Given: A model configuration with an additional key called mode.
        When: Load the model.
        Expect: A ValueError names mode as unknown.
        Why: Misspelled settings must not be ignored.
        """
        self.write({"model": "fno", "parameters": {}, "mode": 4})
        with self.assertRaisesRegex(ValueError, "mode"):
            load_model(self.path)

    def test_missing_parameters_key_is_rejected(self):
        """This test aims to verify that load_model requires the parameters key.

        Test ID: MC07
        Given: A configuration containing only a model name.
        When: Load the model.
        Expect: A ValueError names the missing parameters key.
        Why: Model arguments must have an explicit location in the configuration.
        """
        self.write({"model": "fno"})
        with self.assertRaisesRegex(ValueError, "parameters"):
            load_model(self.path)

    def test_nonobject_parameters_are_rejected(self):
        """This test aims to verify that load_model requires parameters to be an object.

        Test ID: MC08
        Given: A model configuration whose parameters are a list.
        When: Load the model.
        Expect: A TypeError identifies parameters.
        Why: Constructor settings need explicit names and values.
        """
        self.write({"model": "sno", "parameters": []})
        with self.assertRaisesRegex(TypeError, "parameters must be an object"):
            load_model(self.path)

    def test_unknown_model_parameter_is_rejected(self):
        """This test aims to verify that load_model rejects unknown constructor parameters.

        Test ID: MC09
        Given: An FNO configuration with a misspelled Fourier mode parameter.
        When: Load the model.
        Expect: A TypeError names the unexpected argument.
        Why: A misspelled setting must not silently fall back to a default.
        """
        self.write(
            {
                "model": "fno",
                "parameters": {"in_channels": 2, "out_channels": 1, "n_mode": [6, 4]},
            }
        )
        with self.assertRaisesRegex(TypeError, "n_mode"):
            load_model(self.path)

    def test_invalid_model_parameter_is_rejected(self):
        """This test aims to verify that load_model preserves constructor validation.

        Test ID: MC10
        Given: An FNO configuration with zero Fourier modes.
        When: Load the model.
        Expect: A ValueError identifies n_modes.
        Why: Reading JSON must not bypass the model's correctness checks.
        """
        self.write(
            {
                "model": "fno",
                "parameters": {"in_channels": 2, "out_channels": 1, "n_modes": [0, 4]},
            }
        )
        with self.assertRaisesRegex(ValueError, "n_modes"):
            load_model(self.path)

    def test_configuration_must_be_an_object(self):
        """This test aims to verify that load_model rejects a JSON array at the top level.

        Test ID: MC11
        Given: A JSON configuration containing an array.
        When: Load the model.
        Expect: A TypeError identifies the model configuration.
        Why: The model and its parameters must be identified by name.
        """
        self.write([])
        with self.assertRaisesRegex(TypeError, "configuration must be an object"):
            load_model(self.path)

    def test_model_name_must_be_a_string(self):
        """This test aims to verify that load_model rejects a non-string model name.

        Test ID: MC12
        Given: A model configuration with a list as its name.
        When: Load the model.
        Expect: A TypeError identifies model.
        Why: Only explicit model names are valid.
        """
        self.write({"model": [], "parameters": {}})
        with self.assertRaisesRegex(TypeError, "model must be a string"):
            load_model(self.path)
