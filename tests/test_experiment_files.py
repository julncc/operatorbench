"""Check run directories, provenance and safe metadata updates."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from operatorbench.data.case_data import load_source_case
from operatorbench.experiments.experiment_config import load_experiment, selected_case
from operatorbench.experiments.experiment_files import (
    create_pretraining,
    create_run,
    save_result,
    set_status,
    verify_run,
)

EXAMPLE = Path(__file__).resolve().parent / "fixtures" / "single_experiment.json"


class ExperimentFilesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.preparation = self.root / "prepared"
        (self.preparation / "data").mkdir(parents=True)
        for name in (
            "preparation.json",
            "split.csv",
            "folds.csv",
            "data/manifest.json",
        ):
            (self.preparation / name).write_text(f"saved {name}\n")
        config = json.loads(EXAMPLE.read_text())
        config["data"]["cases"][0]["artifact_path"] = str(self.preparation)
        config_path = self.root / "experiment.json"
        config_path.write_text(json.dumps(config))
        self.settings = load_experiment(config_path)
        self.architecture = {"model": "lsno", "width": 10}
        case = self.settings["data"]["cases"][0]
        self.snapshot = {
            "schema": 2,
            "source": deepcopy(case["source"]),
            "task": deepcopy(case["task"]),
            "split": deepcopy(case["split"]),
            "fold": self.settings["run"]["fold"],
            "membership": {
                role: [{"record_id": role + "-record", "group_id": role + "-group"}]
                for role in ("train", "val", "test")
            },
            "layout": {
                "shape": [50, 128, 128, 1],
                "channels": [{"field_name": "state", "component": None, "unit": None}],
                "coordinate_units": [None, None, None],
                "static_channels": [],
            },
        }

    def create(self):
        return create_run(
            self.settings, architecture=self.architecture, data_snapshot=self.snapshot
        )

    def test_run_directory_is_under_selected_preparation(self):
        """This test aims to verify that create_run places a run under its selected data.

        Test ID: EF01
        Given: A resolved diffusion case and run name history-10.
        When: Create the run.
        Expect: The returned path is the preparation's runs/history-10 directory.
        Why: Runs for one problem must remain beside the shared data and split.
        """
        self.assertEqual(self.create(), self.preparation / "runs" / "history-10")

    def test_saved_configuration_matches_resolved_settings(self):
        """This test aims to verify that config.json contains the resolved settings.

        Test ID: EF02
        Given: Resolved experiment settings with an absolute preparation path.
        When: Create a run and read config.json.
        Expect: The JSON object equals the supplied settings.
        Why: A run must record the settings used to construct its data and model.
        """
        run = self.create()
        self.assertEqual(json.loads((run / "config.json").read_text()), self.settings)

    def test_saved_architecture_matches_supplied_description(self):
        """This test aims to verify that architecture.json contains the supplied description.

        Test ID: EF03
        Given: An architecture object identifying LSNO and its width.
        When: Create a run and read architecture.json.
        Expect: The saved object equals the supplied object.
        Why: Model details must remain available after training.
        """
        run = self.create()
        self.assertEqual(
            json.loads((run / "architecture.json").read_text()), self.architecture
        )

    def test_run_records_fold_seed_and_case(self):
        """This test aims to verify that run.json records the selected fold, seed and case.

        Test ID: EF04
        Given: Case diffusion, fold zero and seed 17.
        When: Create a run and inspect its metadata.
        Expect: The case, fold and seed match those settings.
        Why: These values identify the data partition and training randomness.
        """
        metadata = json.loads((self.create() / "run.json").read_text())
        self.assertEqual(
            (metadata["case"], metadata["fold"], metadata["seed"]), ("diffusion", 0, 17)
        )

    def test_hashes_identify_preparation_files(self):
        """This test aims to verify that run.json records the preparation file hashes.

        Test ID: EF05
        Given: Four preparation files with known bytes.
        When: Create a run and inspect the recorded checksums.
        Expect: Each SHA-256 matches its actual file bytes.
        Why: A resumed run needs to detect a changed manifest or split.
        """
        metadata = json.loads((self.create() / "run.json").read_text())
        hashes = metadata["preparation_sha256"]
        names = ("preparation.json", "split.csv", "folds.csv", "data/manifest.json")
        self.assertEqual(set(hashes), set(names))
        for name in names:
            expected = hashlib.sha256(
                (self.preparation / name).read_bytes()
            ).hexdigest()
            self.assertEqual(hashes[name], expected)

    def test_unknown_source_revisions_are_null(self):
        """This test aims to verify that unavailable source revisions remain unknown.

        Test ID: EF06
        Given: A run created without supplying source revisions.
        When: Read its run.json.
        Expect: Datum and operatorbench revisions are null.
        Why: An unrecorded revision must never be guessed.
        """
        metadata = json.loads((self.create() / "run.json").read_text())
        self.assertEqual(
            metadata["source_revisions"], {"datum": None, "operatorbench": None}
        )

    def test_supplied_source_revisions_are_saved(self):
        """This test aims to verify that supplied source revisions are recorded.

        Test ID: EF07
        Given: Explicit revisions abc123 for Datum and def456 for operatorbench.
        When: Create a run and read its metadata.
        Expect: Both revisions match the supplied values.
        Why: Source versions can affect numerical data and model behavior.
        """
        revisions = {"datum": "abc123", "operatorbench": "def456"}
        run = create_run(
            self.settings,
            architecture=self.architecture,
            source_revisions=revisions,
            data_snapshot=self.snapshot,
        )
        self.assertEqual(
            json.loads((run / "run.json").read_text())["source_revisions"], revisions
        )

    def test_package_versions_are_recorded(self):
        """This test aims to verify that runtime version information is saved.

        Test ID: EF08
        Given: The current Python and package environment.
        When: Create a run and read the versions object.
        Expect: Python and the six relevant package names are present, with unknown packages as null.
        Why: Dependency versions help explain differences between experiments.
        """
        versions = json.loads((self.create() / "run.json").read_text())["versions"]
        self.assertEqual(
            set(versions),
            {
                "python",
                "datum",
                "operatorbench",
                "numpy",
                "torch",
                "neuraloperator",
                "lightning",
            },
        )
        self.assertIsInstance(versions["python"], str)
        self.assertTrue(
            all(value is None or isinstance(value, str) for value in versions.values())
        )

    def test_existing_run_is_not_overwritten(self):
        """This test aims to verify that an existing run cannot be recreated.

        Test ID: EF09
        Given: A run containing a saved configuration.
        When: Create the same run again.
        Expect: FileExistsError is raised and the original config bytes are unchanged.
        Why: A repeated command must not destroy an earlier experiment.
        """
        run = self.create()
        before = (run / "config.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertEqual((run / "config.json").read_bytes(), before)

    def test_invalid_json_is_rejected_before_directory_creation(self):
        """This test aims to verify that unserializable architecture values are rejected before creation.

        Test ID: EF10
        Given: An architecture containing a nonfinite value.
        When: Attempt to create a run.
        Expect: A ValueError is raised and no runs directory is created.
        Why: Bad metadata must not leave a directory that looks like an experiment.
        """
        with self.assertRaises(ValueError):
            create_run(
                self.settings,
                architecture={"width": float("nan")},
                data_snapshot=self.snapshot,
            )
        self.assertFalse((self.preparation / "runs").exists())

    def test_missing_preparation_file_is_rejected(self):
        """This test aims to verify that run creation requires the saved split file.

        Test ID: EF11
        Given: A preparation with split.csv missing.
        When: Attempt to create a run.
        Expect: FileNotFoundError is raised before the runs directory is created.
        Why: A run without a saved membership cannot identify its training data.
        """
        (self.preparation / "split.csv").unlink()
        with self.assertRaises(FileNotFoundError):
            self.create()
        self.assertFalse((self.preparation / "runs").exists())

    def test_created_status_is_recorded(self):
        """This test aims to verify that a new run starts in created status.

        Test ID: EF12
        Given: A newly created experiment run.
        When: Read run.json.
        Expect: Its status is created.
        Why: Creating files must not claim that training has started or finished.
        """
        self.assertEqual(
            json.loads((self.create() / "run.json").read_text())["status"], "created"
        )

    def test_status_update_keeps_provenance(self):
        """This test aims to verify that setting running status preserves run provenance.

        Test ID: EF13
        Given: A created run with recorded preparation checksums.
        When: Change its status to running.
        Expect: The status changes and the preparation checksums remain unchanged.
        Why: Status updates must not erase the identity of the data.
        """
        run = self.create()
        before = json.loads((run / "run.json").read_text())
        set_status(run, "running")
        after = json.loads((run / "run.json").read_text())
        self.assertEqual(after["status"], "running")
        self.assertEqual(after["preparation_sha256"], before["preparation_sha256"])

    def test_invalid_status_transition_is_rejected(self):
        """This test aims to verify that a created run cannot be marked completed directly.

        Test ID: EF14
        Given: A newly created run that has never started.
        When: Set its status to completed.
        Expect: A ValueError identifies the invalid transition.
        Why: The metadata must not claim a finished run without training.
        """
        run = self.create()
        with self.assertRaisesRegex(ValueError, "invalid status transition"):
            set_status(run, "completed")

    def test_failed_run_can_be_marked_running_again(self):
        """This test aims to verify that a failed run can be restarted explicitly.

        Test ID: EF15
        Given: A run marked running and then failed.
        When: Set its status back to running.
        Expect: The recorded status is running.
        Why: A runner must be able to resume an interrupted experiment.
        """
        run = self.create()
        set_status(run, "running")
        set_status(run, "failed")
        set_status(run, "running")
        self.assertEqual(
            json.loads((run / "run.json").read_text())["status"], "running"
        )

    def test_completion_requires_a_result(self):
        """This test aims to verify that a completed run has a saved result.

        Test ID: EF16
        Given: A running experiment without result.json.
        When: Mark it completed.
        Expect: FileNotFoundError is raised and the status stays running.
        Why: Completion must not be recorded before the result is saved.
        """
        run = self.create()
        set_status(run, "running")
        with self.assertRaises(FileNotFoundError):
            set_status(run, "completed")
        self.assertEqual(
            json.loads((run / "run.json").read_text())["status"], "running"
        )

    def test_result_is_saved_before_completion(self):
        """This test aims to verify that a running experiment saves its final result.

        Test ID: EF17
        Given: A running experiment and a test relative error of 0.2.
        When: Save the result and mark the run completed.
        Expect: result.json contains the supplied error and the status is completed.
        Why: Evaluation results must remain accessible after a successful run.
        """
        run = self.create()
        set_status(run, "running")
        save_result(run, {"test_relative_l2": 0.2})
        set_status(run, "completed")
        self.assertEqual(
            json.loads((run / "result.json").read_text()), {"test_relative_l2": 0.2}
        )
        self.assertEqual(
            json.loads((run / "run.json").read_text())["status"], "completed"
        )

    def test_result_cannot_be_overwritten(self):
        """This test aims to verify that a saved result cannot be replaced silently.

        Test ID: EF18
        Given: A running experiment with a saved test error of 0.2.
        When: Attempt to save a second result with error 0.5.
        Expect: FileExistsError is raised and the first result remains unchanged.
        Why: Repeated evaluation must not destroy an existing result.
        """
        run = self.create()
        set_status(run, "running")
        save_result(run, {"error": 0.2})
        with self.assertRaises(FileExistsError):
            save_result(run, {"error": 0.5})
        self.assertEqual(json.loads((run / "result.json").read_text()), {"error": 0.2})

    def test_pretraining_has_its_own_stage_directory(self):
        """This test aims to verify that pretraining gets separate status and result files.

        Test ID: EF19
        Given: A running experiment with no pretraining stage.
        When: Create pretraining, start it and save its result.
        Expect: Its run.json and result.json are inside the pretraining directory.
        Why: Pretraining and joint training must not overwrite each other's records.
        """
        run = self.create()
        set_status(run, "running")
        stage = create_pretraining(run)
        set_status(stage, "running")
        save_result(stage, {"loss": 0.3})
        set_status(stage, "completed")
        self.assertEqual(stage, run / "pretraining")
        self.assertEqual(json.loads((stage / "result.json").read_text()), {"loss": 0.3})
        self.assertEqual(
            json.loads((stage / "run.json").read_text())["status"], "completed"
        )

    def test_verify_run_accepts_unchanged_files(self):
        """This test aims to verify that an unchanged run can pass the resume checks.

        Test ID: EF20
        Given: A run with its original settings and preparation files.
        When: Verify the run using the same settings.
        Expect: Verification returns without an error.
        Why: An unchanged experiment should be eligible for explicit resume.
        """
        run = self.create()
        self.assertIsNone(verify_run(run, self.settings))

    def test_verify_run_rejects_different_settings(self):
        """This test aims to verify that resume checks reject changed settings.

        Test ID: EF21
        Given: A run created with seed 17 and a new configuration with seed 18.
        When: Verify the run against the new configuration.
        Expect: A ValueError identifies the settings mismatch.
        Why: Resuming must not silently change the training experiment.
        """
        run = self.create()
        changed = deepcopy(self.settings)
        changed["run"]["seed"] = 18
        with self.assertRaisesRegex(ValueError, "settings do not match"):
            verify_run(run, changed)

    def test_verify_run_detects_changed_split(self):
        """This test aims to verify that resume checks detect changed split membership.

        Test ID: EF22
        Given: A run whose saved split.csv is modified after run creation.
        When: Verify the run using its original settings.
        Expect: A ValueError names split.csv.
        Why: A different train/validation/test split would invalidate a resume.
        """
        run = self.create()
        (self.preparation / "split.csv").write_text("changed split\n")
        with self.assertRaisesRegex(ValueError, "split.csv"):
            verify_run(run, self.settings)

    def test_verify_run_detects_changed_architecture(self):
        """This test aims to verify that resume checks detect changed architecture metadata.

        Test ID: EF23
        Given: A run whose architecture.json is modified after creation.
        When: Verify the run using its original settings.
        Expect: A ValueError identifies architecture.json.
        Why: Resume must not silently use a different model description.
        """
        run = self.create()
        (run / "architecture.json").write_text('{"model": "fno"}')
        with self.assertRaisesRegex(ValueError, "architecture.json has changed"):
            verify_run(run, self.settings)

    def test_unsafe_run_name_is_rejected(self):
        """This test aims to verify that a run name cannot escape its runs directory.

        Test ID: EF24
        Given: Resolved settings modified to use the name ../outside.
        When: Attempt to create a run.
        Expect: A ValueError identifies the run name.
        Why: Experiment artifacts must remain under the selected preparation.
        """
        self.settings["run"]["name"] = "../outside"
        with self.assertRaisesRegex(ValueError, "run.name"):
            self.create()

    def test_runs_symlink_is_rejected(self):
        """This test aims to verify that a runs directory cannot redirect writes elsewhere.

        Test ID: EF25
        Given: The preparation's runs path is a symbolic link to another directory.
        When: Attempt to create a run.
        Expect: A ValueError identifies the symbolic link.
        Why: An experiment should not unexpectedly write outside its preparation.
        """
        other = self.root / "other"
        other.mkdir()
        (self.preparation / "runs").symlink_to(other, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            self.create()

    def test_create_run_with_real_saved_datum_preparation(self):
        """This test aims to verify that run metadata can identify a real Datum preparation.

        Test ID: EF26
        Given: Six generated trajectories with three saved disjoint folds.
        When: Load the data, create a run and verify its metadata.
        Expect: The run is created beside the data and verification succeeds.
        Why: The experiment files must work with actual saved simulations.
        """
        config = deepcopy(self.settings)
        config["data"]["workers"] = 1
        case = config["data"]["cases"][0]
        case["split"]["n_splits"] = 3
        case["artifact_path"] = str(self.root / "generated")
        case["source"]["n_records"] = 6
        case["source"]["parameters"]["N"] = 8
        loaded = load_source_case(selected_case(config), config["run"]["fold"])
        run = create_run(
            config, architecture=self.architecture, data_snapshot=loaded.snapshot
        )
        verify_run(run, config)
        self.assertEqual(run.parent.parent, loaded.path)

    def test_concurrent_creation_allows_only_one_run(self):
        """This test aims to verify that concurrent creators cannot overwrite the same run.

        Test ID: EF27
        Given: Two threads attempting to create the same experiment directory.
        When: Both creation attempts run concurrently.
        Expect: One creates the run and the other receives FileExistsError.
        Why: Competing launchers must not silently replace each other's metadata.
        """

        def attempt():
            try:
                self.create()
                return "created"
            except FileExistsError:
                return "exists"

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: attempt(), range(2)))
        self.assertCountEqual(results, ["created", "exists"])

    def test_failed_result_publication_leaves_no_partial_file(self):
        """This test aims to verify that failed result publication leaves no partial result.

        Test ID: EF28
        Given: A running experiment and a deliberately failing file publication.
        When: Attempt to save its result.
        Expect: The error propagates and neither result.json nor a temporary file remains.
        Why: A broken write must not appear to be a completed evaluation.
        """
        run = self.create()
        set_status(run, "running")
        with patch(
            "operatorbench.experiments.experiment_files.os.link",
            side_effect=OSError("disk error"),
        ):
            with self.assertRaisesRegex(OSError, "disk error"):
                save_result(run, {"error": 0.2})
        self.assertFalse((run / "result.json").exists())
        self.assertEqual(list(run.glob(".tmp-*")), [])

    def test_failed_status_update_preserves_previous_metadata(self):
        """This test aims to verify that a failed status update preserves the prior metadata.

        Test ID: EF29
        Given: A created run and a deliberately failing atomic file replacement.
        When: Attempt to set its status to running.
        Expect: The error propagates and run.json retains its original bytes.
        Why: A failed update must not corrupt the saved provenance.
        """
        run = self.create()
        before = (run / "run.json").read_bytes()
        with patch(
            "operatorbench.experiments.experiment_files.os.replace",
            side_effect=OSError("disk error"),
        ):
            with self.assertRaisesRegex(OSError, "disk error"):
                set_status(run, "running")
        self.assertEqual((run / "run.json").read_bytes(), before)

    def test_verify_run_detects_modified_configuration_file(self):
        """This test aims to verify that resume checks detect a modified saved configuration.

        Test ID: EF30
        Given: A run whose config.json was changed after creation.
        When: Verify it with the original settings.
        Expect: A ValueError identifies config.json.
        Why: A changed record must not be treated as the original configuration.
        """
        run = self.create()
        (run / "config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "config.json has changed"):
            verify_run(run, self.settings)

    def test_verify_run_rejects_missing_preparation_hash(self):
        """This test aims to verify that resume checks reject incomplete preparation hashes.

        Test ID: EF31
        Given: A run record whose split.csv checksum was removed.
        When: Verify the run with its original settings.
        Expect: A ValueError identifies the incomplete hashes.
        Why: A missing checksum must not silently disable split verification.
        """
        run = self.create()
        path = run / "run.json"
        metadata = json.loads(path.read_text())
        del metadata["preparation_sha256"]["split.csv"]
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "hashes are incomplete"):
            verify_run(run, self.settings)

    def test_result_requires_running_status(self):
        """This test aims to verify that results cannot be saved before a run starts.

        Test ID: EF32
        Given: A newly created run in created status.
        When: Attempt to save an evaluation result.
        Expect: A ValueError identifies the required running status.
        Why: The result must correspond to a stage that was actually started.
        """
        run = self.create()
        with self.assertRaisesRegex(ValueError, "must be running"):
            save_result(run, {"error": 0.1})

    def test_pretraining_directory_cannot_be_recreated(self):
        """This test aims to verify that a pretraining stage cannot be recreated.

        Test ID: EF33
        Given: A running experiment with an existing pretraining stage.
        When: Create the pretraining stage a second time.
        Expect: FileExistsError is raised.
        Why: The stage's prior status and result must not be overwritten.
        """
        run = self.create()
        set_status(run, "running")
        create_pretraining(run)
        with self.assertRaises(FileExistsError):
            create_pretraining(run)

    def test_completed_run_cannot_be_reopened(self):
        """This test aims to verify that a completed experiment cannot be restarted in place.

        Test ID: EF34
        Given: A run with a saved result and completed status.
        When: Attempt to mark it running again.
        Expect: A ValueError rejects the transition.
        Why: A completed result must remain associated with its finished run.
        """
        run = self.create()
        set_status(run, "running")
        save_result(run, {"error": 0.1})
        set_status(run, "completed")
        with self.assertRaisesRegex(ValueError, "invalid status transition"):
            set_status(run, "running")


if __name__ == "__main__":
    unittest.main()
