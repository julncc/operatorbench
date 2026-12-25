"""Check source/task declarations and their compatibility with Datum preparation."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from textwrap import dedent
import unittest
from unittest.mock import patch

import numpy as np

from datum.config import GeneratedSourceConfig, WellSourceConfig
from datum.preparation import (
    GroupKFoldConfig,
    RepeatedHoldoutConfig,
    load_prepared,
    prepare_generated,
)
from operatorbench.data.data_config import (
    CaseConfig,
    ForecastConfig,
    OfficialSplitConfig,
    parse_case_config,
)

ROOT = Path("/experiment")
WORKSPACE = Path(__file__).resolve().parents[2]


def generated_request():
    return {
        "name": "diffusion",
        "artifact_path": "runs/diffusion",
        "source": {
            "kind": "generated",
            "provider": "datum",
            "source_id": "diffusion",
            "problem": "controlled_diffusion",
            "n_records": 6,
            "generation_seed": 31,
            "parameters": {"N": 8, "T": 3, "dt": 0.1, "ic_max_mode": 2},
        },
        "split": {"policy": "group_kfold", "n_splits": 3, "seed": 43},
        "folds": [2, 0],
        "task": {"fields": ["state"], "history": 1, "frames": 3},
    }


def well_request():
    value = generated_request()
    value.update(name="well", artifact_path="runs/well", folds=[0])
    value["source"] = {
        "kind": "external",
        "provider": "the_well",
        "source_id": "well-alias",
        "dataset_id": "well-release-1",
        "dataset_name": "turbulent_radiative_layer_2D",
        "data_path": "raw/well",
        "revision": "release-1",
    }
    value["split"] = {"policy": "official"}
    value["task"] = {"fields": ["density", "velocity"], "history": 1, "frames": 3}
    return value


def holdout_request():
    value = generated_request()
    value["split"] = {
        "policy": "repeated_holdout",
        "n_repeats": 3,
        "n_val_groups": 1,
        "n_test_groups": 2,
        "test_policy": "fixed",
        "seed": 43,
    }
    return value


class DataConfigTests(unittest.TestCase):
    def test_forecast_keeps_field_order(self):
        """This test aims to verify that ForecastConfig preserves the requested field order.

        Test ID: DCFG01
        Given: Velocity precedes density in an explicit field list.
        When: Construct the forecast declaration.
        Expect: The field tuple is velocity then density.
        Why: Channel packing must follow an explicit reproducible order.
        """
        task = ForecastConfig(fields=["velocity", "density"], history=2, frames=7)
        self.assertEqual(task.fields, ("velocity", "density"))

    def test_forecast_copies_field_list(self):
        """This test aims to verify that ForecastConfig owns its field selection.

        Test ID: DCFG02
        Given: A caller-owned field list contains state.
        When: Construct the declaration and mutate the original list.
        Expect: The declaration still selects only state.
        Why: Caller mutation must not change the experiment task.
        """
        fields = ["state"]
        task = ForecastConfig(fields=fields, history=1, frames=3)
        fields.append("mask")
        self.assertEqual(task.fields, ("state",))

    def test_fields_require_ordered_sequence(self):
        """This test aims to verify that ForecastConfig rejects unordered or scalar field selections.

        Test ID: DCFG03
        Given: A string, set, mapping or None is supplied as fields.
        When: Construct each forecast declaration.
        Expect: Each selection raises TypeError.
        Why: A channel order cannot be inferred from an unordered selection.
        """
        for fields in ("state", {"state"}, {"state": 1}, None):
            with self.subTest(fields=fields), self.assertRaises(TypeError):
                ForecastConfig(fields=fields, history=1, frames=3)

    def test_fields_cannot_be_empty(self):
        """This test aims to verify that ForecastConfig requires a forecast field.

        Test ID: DCFG04
        Given: An empty field list.
        When: Construct the declaration.
        Expect: ValueError names task.fields.
        Why: An empty model state cannot define prediction targets.
        """
        with self.assertRaisesRegex(ValueError, "task.fields"):
            ForecastConfig(fields=[], history=1, frames=3)

    def test_fields_cannot_repeat(self):
        """This test aims to verify that ForecastConfig rejects repeated field names.

        Test ID: DCFG05
        Given: State is selected twice.
        When: Construct the declaration.
        Expect: ValueError rejects the duplicate.
        Why: A repeated field would silently duplicate prediction channels.
        """
        with self.assertRaises(ValueError):
            ForecastConfig(fields=["state", "state"], history=1, frames=3)

    def test_field_names_are_nonblank_strings(self):
        """This test aims to verify that ForecastConfig requires nonblank string field names.

        Test ID: DCFG06
        Given: An empty string, whitespace or an integer field name.
        When: Construct each declaration.
        Expect: TypeError or ValueError rejects each name.
        Why: The adapter needs explicit field identities rather than positions.
        """
        for name in ("", "  ", 1):
            with self.subTest(name=name), self.assertRaises((TypeError, ValueError)):
                ForecastConfig(fields=[name], history=1, frames=3)

    def test_history_requires_python_integer(self):
        """This test aims to verify that ForecastConfig rejects noninteger history counts.

        Test ID: DCFG07
        Given: Boolean, fractional and string history counts.
        When: Construct each forecast declaration.
        Expect: TypeError names task.history.
        Why: History counts must not be coerced from other types.
        """
        for history in (True, 1.5, "1"):
            with (
                self.subTest(history=history),
                self.assertRaisesRegex(TypeError, "task.history"),
            ):
                ForecastConfig(fields=["state"], history=history, frames=3)

    def test_history_is_positive(self):
        """This test aims to verify that ForecastConfig requires at least one context frame.

        Test ID: DCFG08
        Given: Zero and negative history counts.
        When: Construct each forecast declaration.
        Expect: ValueError names task.history.
        Why: Autoregressive prediction needs an initial context.
        """
        for history in (0, -1):
            with (
                self.subTest(history=history),
                self.assertRaisesRegex(ValueError, "task.history"),
            ):
                ForecastConfig(fields=["state"], history=history, frames=3)

    def test_frames_require_python_integer(self):
        """This test aims to verify that ForecastConfig rejects noninteger total frame counts.

        Test ID: DCFG09
        Given: Boolean, fractional and string frame counts.
        When: Construct each declaration.
        Expect: TypeError names task.frames.
        Why: Stored observations are selected by integer counts.
        """
        for frames in (True, 3.5, "3"):
            with (
                self.subTest(frames=frames),
                self.assertRaisesRegex(TypeError, "task.frames"),
            ):
                ForecastConfig(fields=["state"], history=1, frames=frames)

    def test_frames_include_context_and_target(self):
        """This test aims to verify that ForecastConfig requires at least two stored frames.

        Test ID: DCFG10
        Given: Total frame counts zero, one and negative one.
        When: Construct each declaration.
        Expect: ValueError names task.frames.
        Why: At least one context and one target are needed.
        """
        for frames in (0, 1, -1):
            with (
                self.subTest(frames=frames),
                self.assertRaisesRegex(ValueError, "task.frames"),
            ):
                ForecastConfig(fields=["state"], history=1, frames=frames)

    def test_history_leaves_forecast_target(self):
        """This test aims to verify that ForecastConfig rejects history consuming every selected frame.

        Test ID: DCFG11
        Given: History is equal to or greater than three selected frames.
        When: Construct the declaration.
        Expect: ValueError identifies the history/frame relationship.
        Why: The task must leave observations to predict.
        """
        for history in (3, 4):
            with (
                self.subTest(history=history),
                self.assertRaisesRegex(ValueError, "less than"),
            ):
                ForecastConfig(fields=["state"], history=history, frames=3)

    def test_both_well_sources_use_official_membership(self):
        """This test aims to verify that parse_case_config retains the two supported Well source declarations.

        Test ID: DCFG12
        Given: Each supported dataset name with a collection identity and revision.
        When: Parse its official-membership case.
        Expect: A WellSourceConfig retains identity, revision, raw path and the single assignment.
        Why: External experiment configuration must identify the intended immutable collection.
        """
        for name in ("turbulent_radiative_layer_2D", "helmholtz_staircase"):
            value = well_request()
            value["source"]["dataset_name"] = name
            case = parse_case_config(value, base_dir=ROOT)
            with self.subTest(dataset=name):
                self.assertIsInstance(case.source, WellSourceConfig)
                self.assertEqual(case.source.dataset_name, name)
                self.assertEqual(case.source.dataset_id, "well-release-1")
                self.assertEqual(case.source.revision, "release-1")
                self.assertEqual(case.source.data_path, ROOT / "raw/well")
                self.assertIsInstance(case.split, OfficialSplitConfig)
                self.assertEqual(case.folds, (0,))

    def test_generated_configuration_retains_seed_and_parameters(self):
        """This test aims to verify that parse_case_config preserves generated scientific settings.

        Test ID: DCFG13
        Given: A six-record diffusion source with distinct generation and split seeds.
        When: Parse the case.
        Expect: Datum source and split types retain the supplied parameters and seeds.
        Why: Supporting external sources must preserve reproducible generated experiments.
        """
        case = parse_case_config(generated_request(), base_dir=ROOT)
        self.assertIsInstance(case.source, GeneratedSourceConfig)
        self.assertEqual(case.source.generation_seed, 31)
        self.assertEqual(case.source.n_records, 6)
        self.assertEqual(
            dict(case.source.parameters), {"N": 8, "T": 3, "dt": 0.1, "ic_max_mode": 2}
        )
        self.assertEqual(case.split, GroupKFoldConfig(n_splits=3, seed=43))

    def test_repeated_holdout_configuration_is_preserved(self):
        """This test aims to verify that parse_case_config preserves repeated grouped holdout settings.

        Test ID: DCFG14
        Given: Three repeats with one validation group and two fixed test groups.
        When: Parse the generated case.
        Expect: All holdout counts, policy and seed are retained.
        Why: Existing repeated-holdout experiments must remain expressible.
        """
        case = parse_case_config(holdout_request(), base_dir=ROOT)
        self.assertEqual(
            case.split,
            RepeatedHoldoutConfig(
                n_repeats=3,
                n_val_groups=1,
                n_test_groups=2,
                test_policy="fixed",
                seed=43,
            ),
        )

    def test_fold_selection_preserves_order(self):
        """This test aims to verify that CaseConfig preserves assignment execution order.

        Test ID: DCFG15
        Given: Selected folds are two then zero.
        When: Parse the case.
        Expect: The case retains the tuple two then zero.
        Why: Case execution must follow the declared assignment order.
        """
        value = generated_request()
        case = parse_case_config(value, base_dir=ROOT)
        self.assertEqual(case.folds, (2, 0))

    def test_fold_selection_requires_ordered_sequence(self):
        """This test aims to verify that CaseConfig rejects unordered fold selections.

        Test ID: DCFG16
        Given: A scalar, set, mapping or None for folds.
        When: Replace the fold selection in a valid case.
        Expect: TypeError identifies folds.
        Why: Execution order must be supplied explicitly.
        """
        case = parse_case_config(generated_request(), base_dir=ROOT)
        for folds in (0, {0}, {0: 1}, None):
            with self.subTest(folds=folds), self.assertRaisesRegex(TypeError, "folds"):
                replace(case, folds=folds)

    def test_fold_selection_is_nonempty(self):
        """This test aims to verify that CaseConfig requires a selected assignment.

        Test ID: DCFG17
        Given: An empty fold list.
        When: Replace a valid case selection.
        Expect: ValueError identifies folds.
        Why: A case must name an assignment to execute.
        """
        case = parse_case_config(generated_request(), base_dir=ROOT)
        with self.assertRaisesRegex(ValueError, "folds"):
            replace(case, folds=[])

    def test_fold_indices_are_nonnegative_python_integers(self):
        """This test aims to verify that CaseConfig validates assignment indices without coercion.

        Test ID: DCFG18
        Given: Boolean, fractional, string and negative indices.
        When: Replace a valid case selection with each index.
        Expect: TypeError or ValueError rejects every invalid index.
        Why: Assignments are addressed by nonnegative integer identity.
        """
        case = parse_case_config(generated_request(), base_dir=ROOT)
        for index in (True, 0.5, "0", -1):
            with self.subTest(index=index), self.assertRaises((TypeError, ValueError)):
                replace(case, folds=[index])

    def test_fold_indices_are_unique(self):
        """This test aims to verify that CaseConfig rejects repeated assignment execution.

        Test ID: DCFG19
        Given: Fold zero occurs twice.
        When: Replace a valid case selection.
        Expect: ValueError identifies duplicate folds.
        Why: Duplicate selection must not launch the same experiment twice.
        """
        case = parse_case_config(generated_request(), base_dir=ROOT)
        with self.assertRaisesRegex(ValueError, "duplicates"):
            replace(case, folds=[0, 0])

    def test_generated_fold_indices_are_in_range(self):
        """This test aims to verify that CaseConfig rejects nonexistent generated assignments.

        Test ID: DCFG20
        Given: Index three for a three-fold or three-repeat plan.
        When: Parse each case.
        Expect: ValueError identifies the assignment count.
        Why: A selected index must exist in the declared plan.
        """
        for value in (generated_request(), holdout_request()):
            value["folds"] = [3]
            with (
                self.subTest(policy=value["split"]["policy"]),
                self.assertRaisesRegex(ValueError, "assignment count"),
            ):
                parse_case_config(value, base_dir=ROOT)

    def test_well_rejects_resampled_split_policies(self):
        """This test aims to verify that CaseConfig requires official membership for Well sources.

        Test ID: DCFG21
        Given: A Well case with either generated split policy.
        When: Parse the case.
        Expect: ValueError requires the official split policy.
        Why: External roles must not be resampled into experimental folds.
        """
        for split in (generated_request()["split"], holdout_request()["split"]):
            value = well_request()
            value["split"] = split
            with (
                self.subTest(policy=split["policy"]),
                self.assertRaisesRegex(ValueError, "official split"),
            ):
                parse_case_config(value, base_dir=ROOT)

    def test_generated_rejects_official_split_policy(self):
        """This test aims to verify that CaseConfig rejects official membership for generated sources.

        Test ID: DCFG22
        Given: A generated source with an official policy.
        When: Parse the case.
        Expect: ValueError requires a generated split policy.
        Why: Generated data has no native official directory assignment.
        """
        value = generated_request()
        value["split"] = {"policy": "official"}
        with self.assertRaisesRegex(ValueError, "generated sources require"):
            parse_case_config(value, base_dir=ROOT)

    def test_official_membership_has_only_assignment_zero(self):
        """This test aims to verify that CaseConfig allows only the single official assignment.

        Test ID: DCFG23
        Given: A Well case selecting one or zero followed by one.
        When: Parse each case.
        Expect: ValueError requires folds zero only.
        Why: One official membership must not be presented as repeated evaluation folds.
        """
        for folds in ([1], [0, 1]):
            value = well_request()
            value["folds"] = folds
            with (
                self.subTest(folds=folds),
                self.assertRaisesRegex(ValueError, "official membership"),
            ):
                parse_case_config(value, base_dir=ROOT)

    def test_kfold_count_cannot_exceed_records(self):
        """This test aims to verify that CaseConfig rejects impossible group k-fold declarations.

        Test ID: DCFG24
        Given: Seven partitions requested for six records.
        When: Parse the generated case.
        Expect: ValueError identifies n_splits.
        Why: There cannot be more independent groups than records.
        """
        value = generated_request()
        value["split"]["n_splits"] = 7
        with self.assertRaisesRegex(ValueError, "n_splits"):
            parse_case_config(value, base_dir=ROOT)

    def test_holdout_counts_leave_training_records(self):
        """This test aims to verify that CaseConfig rejects holdout counts consuming the population.

        Test ID: DCFG25
        Given: Three validation and three test groups for six records.
        When: Parse the generated case.
        Expect: ValueError requires records for training.
        Why: Even the maximum possible group count must leave a training role.
        """
        value = holdout_request()
        value["split"].update(n_val_groups=3, n_test_groups=3)
        with self.assertRaisesRegex(ValueError, "leave records"):
            parse_case_config(value, base_dir=ROOT)

    def test_source_discriminators_are_explicit(self):
        """This test aims to verify that parse_case_config rejects unsupported source/provider combinations.

        Test ID: DCFG26
        Given: Missing or incompatible generated/external provider selectors.
        When: Parse each source declaration.
        Expect: ValueError identifies the source selector.
        Why: A provider must not be guessed from its other fields.
        """
        for kind, provider in (
            (None, "datum"),
            ("generated", "other"),
            ("external", "datum"),
            ("other", "the_well"),
        ):
            value = generated_request()
            value["source"].update(kind=kind, provider=provider)
            with (
                self.subTest(kind=kind, provider=provider),
                self.assertRaisesRegex(ValueError, "source"),
            ):
                parse_case_config(value, base_dir=ROOT)

    def test_unknown_keys_are_rejected(self):
        """This test aims to verify that parse_case_config rejects ignored settings at each declaration level.

        Test ID: DCFG27
        Given: An extra key at case, source, split or task level.
        When: Parse each modified declaration.
        Expect: ValueError names the unknown key.
        Why: Misspellings and resampling controls must not be silently ignored.
        """
        for section in (None, "source", "split", "task"):
            value = well_request()
            target = value if section is None else value[section]
            target["unexpected_setting"] = 1
            with (
                self.subTest(section=section),
                self.assertRaisesRegex(ValueError, "unexpected_setting"),
            ):
                parse_case_config(value, base_dir=ROOT)

    def test_missing_keys_are_rejected(self):
        """This test aims to verify that parse_case_config rejects incomplete case declarations.

        Test ID: DCFG28
        Given: A required case, source, split or task setting is absent.
        When: Parse each incomplete declaration.
        Expect: ValueError identifies the missing key.
        Why: Required scientific choices must not acquire accidental defaults.
        """
        for section, name in (
            (None, "folds"),
            ("source", "dataset_id"),
            ("split", "seed"),
            ("task", "history"),
        ):
            value = generated_request() if section == "split" else well_request()
            target = value if section is None else value[section]
            del target[name]
            with (
                self.subTest(section=section, name=name),
                self.assertRaisesRegex(ValueError, name),
            ):
                parse_case_config(value, base_dir=ROOT)

    def test_official_policy_rejects_seed(self):
        """This test aims to verify that parse_case_config rejects a seed on official membership.

        Test ID: DCFG29
        Given: A Well split declares policy official and seed 43.
        When: Parse the case.
        Expect: ValueError names the extra seed.
        Why: Official directory membership is not a random split.
        """
        value = well_request()
        value["split"]["seed"] = 43
        with self.assertRaisesRegex(ValueError, "seed"):
            parse_case_config(value, base_dir=ROOT)

    def test_paths_preserve_literal_components(self):
        """This test aims to verify that parse_case_config joins paths without changing their meaning.

        Test ID: DCFG30
        Given: Relative paths contain parent, home and environment markers.
        When: Parse with an explicit absolute base.
        Expect: Both paths retain their literal components below that base.
        Why: Lexical cleanup can change path meaning when symlinks are present.
        """
        value = well_request()
        value["artifact_path"] = "../runs/$CASE"
        value["source"]["data_path"] = "~/raw/../$DATA"
        case = parse_case_config(value, base_dir=ROOT)
        self.assertEqual(case.artifact_path, ROOT / "../runs/$CASE")
        self.assertEqual(case.source.data_path, ROOT / "~/raw/../$DATA")

    def test_relative_paths_require_absolute_base(self):
        """This test aims to verify that parse_case_config requires an explicit absolute path base.

        Test ID: DCFG31
        Given: Relative input/output paths with no base or a relative base.
        When: Parse each case.
        Expect: ValueError identifies the missing or relative base.
        Why: The working directory must not implicitly choose the dataset.
        """
        for base in (None, "relative"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                parse_case_config(well_request(), base_dir=base)

    def test_absolute_paths_need_no_base(self):
        """This test aims to verify that parse_case_config preserves explicit absolute paths.

        Test ID: DCFG32
        Given: Absolute raw and artifact paths without base_dir.
        When: Parse the case.
        Expect: Both absolute locations are retained.
        Why: Server configurations can state their locations directly.
        """
        value = well_request()
        value["artifact_path"] = "/results/well"
        value["source"]["data_path"] = "/datasets/well"
        case = parse_case_config(value)
        self.assertEqual(case.artifact_path, Path("/results/well"))
        self.assertEqual(case.source.data_path, Path("/datasets/well"))

    def test_direct_case_requires_absolute_artifact_path(self):
        """This test aims to verify that CaseConfig requires direct callers to supply an absolute output location.

        Test ID: DCFG33
        Given: An otherwise valid case with a relative artifact path.
        When: Replace the output declaration.
        Expect: ValueError names artifact_path.
        Why: Typed construction must not silently use process working-directory state.
        """
        case = parse_case_config(generated_request(), base_dir=ROOT)
        with self.assertRaisesRegex(ValueError, "artifact_path"):
            replace(case, artifact_path="relative")

    def test_input_and_output_declarations_must_differ(self):
        """This test aims to verify that CaseConfig rejects identical Well input/output paths.

        Test ID: DCFG34
        Given: A Well artifact path equal to its raw dataset directory.
        When: Parse the case.
        Expect: ValueError identifies the two path declarations.
        Why: Experiment output must have its own declared location.
        """
        value = well_request()
        value["artifact_path"] = value["source"]["data_path"]
        with self.assertRaisesRegex(ValueError, "must differ"):
            parse_case_config(value, base_dir=ROOT)

    def test_parsing_preserves_caller_mapping(self):
        """This test aims to verify that parse_case_config leaves caller-owned mappings unchanged.

        Test ID: DCFG35
        Given: Nested generated and Well request dictionaries.
        When: Parse each declaration.
        Expect: Each original dictionary equals its untouched copy.
        Why: Parsing must not consume discriminator keys or alter scientific settings.
        """
        for value in (generated_request(), well_request()):
            before = deepcopy(value)
            parse_case_config(value, base_dir=ROOT)
            self.assertEqual(value, before)

    def test_parsed_parameters_are_snapshots(self):
        """This test aims to verify that parse_case_config retains immutable generated parameter values.

        Test ID: DCFG36
        Given: Caller-owned generated parameters.
        When: Parse then change the original parameters.
        Expect: The parsed parameters retain their original values and reject assignment.
        Why: Later caller mutation must not change experiment provenance.
        """
        value = generated_request()
        case = parse_case_config(value, base_dir=ROOT)
        value["source"]["parameters"]["N"] = 32
        self.assertEqual(case.source.parameters["N"], 8)
        with self.assertRaises(TypeError):
            case.source.parameters["N"] = 64

    def test_parsing_has_no_data_or_random_side_effects(self):
        """This test aims to verify that parse_case_config does not read data or generate memberships.

        Test ID: DCFG37
        Given: Filesystem resolution, generation, indexing, split-making and RNG calls are forced to fail.
        When: Parse generated and Well cases with nonexistent paths.
        Expect: Both declarations succeed without triggering any guarded operation.
        Why: Inspecting configuration must remain cheap and independent of local datasets.
        """
        operations = (
            "datum.sources.well.index_well",
            "datum.preparation.make_split_plan",
            "datum.preparation.repeated_holdout",
            "pathlib.Path.resolve",
            "pathlib.Path.stat",
            "builtins.open",
            "datum.preparation.prepare_generated",
            "numpy.random.default_rng",
        )
        with ExitStack() as guards:
            for operation in operations:
                guards.enter_context(
                    patch(operation, side_effect=AssertionError(operation))
                )
            generated = parse_case_config(generated_request(), base_dir=ROOT)
            well = parse_case_config(well_request(), base_dir=ROOT)
        self.assertEqual(generated.split.seed, 43)
        self.assertEqual(well.split.policy, "official")

    def test_import_does_not_require_training_or_hdf5(self):
        """This test aims to verify that data_config imports without model or HDF5 libraries.

        Test ID: DCFG38
        Given: A fresh interpreter rejects imports of torch, neuralop, lightning, h5py and the_well.
        When: Import and construct an official split declaration.
        Expect: The interpreter succeeds without those dependencies.
        Why: Configuration inspection must not require the training or reader backend.
        """
        script = """
        import importlib.abc
        import sys
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'torch', 'neuralop', 'lightning', 'h5py', 'the_well'}:
                    raise AssertionError('unexpected import: ' + fullname)
        sys.meta_path.insert(0, Block())
        from operatorbench.data.data_config import OfficialSplitConfig
        assert OfficialSplitConfig().policy == 'official'
        """
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            str(WORKSPACE / path) for path in ("operatorbench/src", "datum/src")
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", dedent(script)],
            env=environment,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_current_campaign_remains_expressible(self):
        """This test aims to verify that parse_case_config preserves every currently declared generated campaign case.

        Test ID: DCFG39
        Given: The current all_experiments.json per-case source, split, fold and task settings.
        When: Parse each canonical case using the shared declaration parser.
        Expect: Every source setting, selected fold and forecast setting is retained.
        Why: The schema change must preserve existing generated experiment definitions.
        """
        path = WORKSPACE / "operatorbench/examples/all_experiments.json"
        original = json.loads(path.read_text())
        expected_names = {
            "turbulence",
            "navier_stokes",
            "euler_vortex_patches",
            "burgers_inviscid",
            "burgers_viscous",
            "polygonal_shocks",
            "spiral_shocks",
            "sheared_stripes",
            "diffusion_isotropic",
            "diffusion_anisotropic",
            "wave_isotropic",
            "wave_anisotropic",
            "advection_fourier",
            "advection_bent_ridge",
            "advection_anisotropic_ridge",
        }
        self.assertEqual(
            {case["name"] for case in original["data"]["cases"]}, expected_names
        )
        for item in original["data"]["cases"]:
            case = parse_case_config(item, base_dir=ROOT)
            with self.subTest(case=item["name"]):
                source = {
                    key: value for key, value in item["source"].items() if key != "kind"
                }
                self.assertEqual(case.source, GeneratedSourceConfig(**source))
                self.assertEqual(case.split, GroupKFoldConfig(n_splits=5, seed=43))
                self.assertEqual(case.folds, (0, 1, 2, 3, 4))
                self.assertEqual(case.task.fields, tuple(item["task"]["fields"]))
                self.assertEqual(
                    (case.task.history, case.task.frames),
                    (item["task"]["history"], item["task"]["frames"]),
                )

    def test_recipe_availability_is_deferred(self):
        """This test aims to verify that parse_case_config retains a generated recipe selector without invoking a solver.

        Test ID: DCFG40
        Given: A declaration selecting forced_navier_stokes.
        When: Parse its source and generated split.
        Expect: The selector is retained without generation.
        Why: Source configuration must not become a second recipe registry.
        """
        value = generated_request()
        value["source"]["problem"] = "forced_navier_stokes"
        case = parse_case_config(value, base_dir=ROOT)
        self.assertEqual(case.source.problem, "forced_navier_stokes")

    def test_parsed_kfold_case_prepares_and_replays(self):
        """This test aims to verify that parsed generated declarations work with real Datum group-fold preparation.

        Test ID: DCFG41
        Given: Six small diffusion trajectories and three group folds.
        When: Prepare and reload using the parsed source and split.
        Expect: All six records and three disjoint 2/2/2 role assignments are restored.
        Why: Generated experiments need working declarations beyond parser acceptance.
        """
        case = parse_case_config(generated_request(), base_dir=ROOT)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prepared"
            prepare_generated(case.source, path, split=case.split, workers=1)
            records, plan = load_prepared(path)
        self.assertEqual(len(records), 6)
        self.assertEqual(len(plan.folds), 3)
        record_ids = {record.record_id for record in records}
        for fold in plan.folds:
            train, val, test = (
                {ref.record_id for ref in getattr(fold, role)}
                for role in ("train", "val", "test")
            )
            self.assertEqual((len(train), len(val), len(test)), (2, 2, 2))
            self.assertEqual(train | val | test, record_ids)
            self.assertFalse((train & val) | (train & test) | (val & test))
        self.assertEqual(records[0].fields["state"].values.shape, (3, 1, 8, 8))
        np.testing.assert_allclose(records[0].fields["state"].times, [0.0, 0.1, 0.2])

    def test_parsed_holdout_case_prepares_and_replays(self):
        """This test aims to verify that parsed generated declarations work with real Datum repeated holdout preparation.

        Test ID: DCFG42
        Given: Six diffusion records with three repeated fixed-test holdouts.
        When: Prepare and reload using the parsed source and split.
        Expect: All repeats have 3/1/2 roles and share the same test references.
        Why: The external source extension must retain the existing holdout protocol.
        """
        case = parse_case_config(holdout_request(), base_dir=ROOT)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prepared"
            prepare_generated(case.source, path, split=case.split, workers=1)
            records, plan = load_prepared(path)
        self.assertEqual(len(records), 6)
        self.assertEqual(len(plan.folds), 3)
        for fold in plan.folds:
            self.assertEqual(
                tuple(len(getattr(fold, role)) for role in ("train", "val", "test")),
                (3, 1, 2),
            )
            self.assertEqual(fold.test, plan.folds[0].test)

    def test_case_declaration_is_frozen(self):
        """This test aims to verify that CaseConfig cannot be modified in place.

        Test ID: DCFG43
        Given: A parsed generated case.
        When: Assign a different case name.
        Expect: FrozenInstanceError rejects the assignment.
        Why: A validated case must remain stable for its consumers.
        """
        case = parse_case_config(generated_request(), base_dir=ROOT)
        with self.assertRaises(FrozenInstanceError):
            case.name = "changed"

    def test_case_copies_fold_selection(self):
        """This test aims to verify that CaseConfig owns its selected fold list.

        Test ID: DCFG44
        Given: A caller-owned selection of folds two then zero.
        When: Parse the case and reverse the original list.
        Expect: The parsed selection remains two then zero.
        Why: Caller mutation must not change the validated execution order.
        """
        value = generated_request()
        case = parse_case_config(value, base_dir=ROOT)
        value["folds"].reverse()
        self.assertEqual(case.folds, (2, 0))


if __name__ == "__main__":
    unittest.main()
