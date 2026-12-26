"""Keep runner locks, Lightning artifacts and worker results in their output tree."""

from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from operatorbench.experiments import execution, runtime, workers
from operatorbench.experiments.experiment_config import load_experiment
from operatorbench.training.rollout_training import (
    RolloutTraining,
    TrajectoryData,
    make_trainer,
)

from test_runner import small_config
from test_training import ScaleModel, make_case


class TrainingOutputPathTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.sentinel = self.raw / "sentinel.bin"
        self.sentinel.write_bytes(b"unchanged raw bytes")
        config = small_config(self.root)
        case = config["data"]["cases"][0]
        self.artifact = self.root / "artifacts"
        case["artifact_path"] = str(self.artifact)
        case["source"] = {
            "kind": "external",
            "provider": "the_well",
            "source_id": "well",
            "dataset_id": "native-fixture",
            "dataset_name": "helmholtz_staircase",
            "data_path": str(self.raw),
        }
        case["split"] = {"policy": "official"}
        case["folds"] = [0]
        case["task"]["fields"] = ["pressure_re"]
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(config), encoding="utf-8")
        self.settings = load_experiment(self.config_path)
        self.directory = runtime._run_dir(self.settings)
        self.directory.mkdir(parents=True)

    def test_lock_rejects_existing_symbolic_link(self):
        """This test aims to verify that a lock never opens an existing raw-file alias.

        Test ID: TOP01
        Given: A runner lock symlink to a raw sentinel with known bytes.
        When: Acquire the lock.
        Expect: ValueError rejects the link and the sentinel bytes stay unchanged.
        Why: Lock ownership must not depend on a file outside the designated output tree.
        """
        lock = self.directory / ".runner.lock"
        lock.symlink_to(self.sentinel)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            with runtime._file_lock(lock, blocking=False):
                self.fail("an aliased lock was acquired")
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged raw bytes")

    def test_lock_rejects_dangling_symbolic_link(self):
        """This test aims to verify that a dangling lock link cannot create a raw file.

        Test ID: TOP02
        Given: A lock symlink whose raw target does not exist.
        When: Acquire the lock.
        Expect: ValueError occurs and the target remains absent.
        Why: Opening a lock in append mode would otherwise create its external target.
        """
        target = self.raw / "new-lock-target"
        lock = self.directory / ".runner.lock"
        lock.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            with runtime._file_lock(lock, blocking=False):
                self.fail("a dangling aliased lock was acquired")
        self.assertFalse(target.exists())

    def test_lock_rejects_hard_link(self):
        """This test aims to verify that a lock rejects an inode shared with raw data.

        Test ID: TOP03
        Given: A local-looking lock hardlinked to a raw sentinel.
        When: Acquire the lock.
        Expect: ValueError names hard links and preserves the raw bytes.
        Why: Resolving a path alone cannot detect a second name for the same inode.
        """
        lock = self.directory / ".runner.lock"
        lock.hardlink_to(self.sentinel)
        with self.assertRaisesRegex(ValueError, "hard links"):
            with runtime._file_lock(lock, blocking=False):
                self.fail("a shared-inode lock was acquired")
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged raw bytes")

    def test_run_lock_rejects_unsafe_tree_before_creating_lock(self):
        """This test aims to verify that run locking validates existing nested artifacts first.

        Test ID: TOP04
        Given: A run whose nested metric folder links to the raw directory.
        When: Enter the run lock.
        Expect: ValueError occurs before the runner lock is created.
        Why: A coordinator must reject an unsafe run before later status or artifact writes.
        """
        (self.directory / "metrics").symlink_to(self.raw, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            with runtime._run_lock(self.directory):
                self.fail("an unsafe run tree was locked")
        self.assertFalse((self.directory / ".runner.lock").exists())

    def test_logger_rejects_directory_alias_before_construction(self):
        """This test aims to verify that managed CSV logging rejects an external metric directory.

        Test ID: TOP05
        Given: The run metrics directory links to the raw collection.
        When: Configure the worker logger.
        Expect: ValueError occurs before constructing CSVLogger and no raw version folder appears.
        Why: Lightning chooses version filenames internally, so the complete existing subtree needs checking.
        """
        (self.directory / "metrics").symlink_to(self.raw, target_is_directory=True)
        with patch.object(workers, "CSVLogger") as logger:
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                workers._logger(SimpleNamespace(loggers=[]), self.directory)
        logger.assert_not_called()
        self.assertFalse((self.raw / "version_0").exists())

    def test_logger_rejects_nested_hard_link(self):
        """This test aims to verify that managed logging rejects shared nested metric files.

        Test ID: TOP06
        Given: An existing version CSV shares the inode of a raw sentinel.
        When: Configure the worker logger.
        Expect: ValueError occurs before logger construction and preserves the sentinel.
        Why: Existing logger trees must not retain writable aliases outside the run.
        """
        version = self.directory / "metrics" / "version_0"
        version.mkdir(parents=True)
        (version / "metrics.csv").hardlink_to(self.sentinel)
        with patch.object(workers, "CSVLogger") as logger:
            with self.assertRaisesRegex(ValueError, "hard links"):
                workers._logger(SimpleNamespace(loggers=[]), self.directory)
        logger.assert_not_called()
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged raw bytes")

    def test_best_checkpoint_rejects_directory_alias(self):
        """This test aims to verify that best-checkpoint setup rejects an external save directory.

        Test ID: TOP07
        Given: The checkpoints directory links to raw data and contains no last checkpoint.
        When: Configure validation-based checkpoint selection.
        Expect: ValueError occurs before ModelCheckpoint construction.
        Why: Missing last.ckpt must not make an unsafe checkpoint directory look harmless.
        """
        (self.directory / "checkpoints").symlink_to(self.raw, target_is_directory=True)
        with patch.object(workers, "ModelCheckpoint") as callback:
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                workers._best_callback(SimpleNamespace(callbacks=[]), self.directory)
        callback.assert_not_called()

    def test_best_checkpoint_rejects_hard_link(self):
        """This test aims to verify that best-checkpoint setup rejects shared checkpoint inodes.

        Test ID: TOP08
        Given: The local last.ckpt is hardlinked to a raw sentinel.
        When: Configure the checkpoint callback.
        Expect: ValueError occurs before callback construction and preserves the sentinel.
        Why: A local checkpoint name must not permit overwriting another source file.
        """
        checkpoints = self.directory / "checkpoints"
        checkpoints.mkdir()
        (checkpoints / "last.ckpt").hardlink_to(self.sentinel)
        with patch.object(workers, "ModelCheckpoint") as callback:
            with self.assertRaisesRegex(ValueError, "hard links"):
                workers._best_callback(SimpleNamespace(callbacks=[]), self.directory)
        callback.assert_not_called()
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged raw bytes")

    def test_native_trainer_rejects_log_directory_alias(self):
        """This test aims to verify that the standalone trainer confines its native CSV logger.

        Test ID: TOP09
        Given: The requested output folder contains a logs symlink to raw data.
        When: Build the ordinary trainer.
        Expect: ValueError occurs before constructing Lightning's Trainer.
        Why: The low-level training API must protect its own output layout without source metadata.
        """
        (self.directory / "logs").symlink_to(self.raw, target_is_directory=True)
        with patch("operatorbench.training.rollout_training.pl.Trainer") as trainer:
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                make_trainer(output_dir=self.directory, accelerator="cpu", devices=1)
        trainer.assert_not_called()

    def test_native_trainer_rejects_checkpoint_hard_link(self):
        """This test aims to verify that standalone checkpoint setup rejects shared files.

        Test ID: TOP10
        Given: The output checkpoint folder contains a hardlink to a raw sentinel.
        When: Build the ordinary trainer.
        Expect: ValueError occurs before Lightning initialization and leaves raw bytes unchanged.
        Why: Future checkpoint filenames are third-party choices inside a validated tree.
        """
        checkpoints = self.directory / "checkpoints"
        checkpoints.mkdir()
        (checkpoints / "last.ckpt").hardlink_to(self.sentinel)
        with patch("operatorbench.training.rollout_training.pl.Trainer") as trainer:
            with self.assertRaisesRegex(ValueError, "hard links"):
                make_trainer(output_dir=self.directory, accelerator="cpu", devices=1)
        trainer.assert_not_called()
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged raw bytes")

    def test_native_training_preserves_regular_output_flow(self):
        """This test aims to verify that confinement allows real training in an ordinary output tree.

        Test ID: TOP11
        Given: A tiny generated-style eager case and a fresh local model output folder.
        When: Fit one actual CPU epoch through the shared trainer.
        Expect: A last checkpoint and training CSV appear beneath the output while raw bytes stay unchanged.
        Why: Output validation must preserve normal optimizer, logging and checkpoint behavior.
        """
        module = RolloutTraining(ScaleModel(), loss="mse", checkpoint_steps=False)
        trainer = make_trainer(
            output_dir=self.directory,
            accelerator="cpu",
            devices=1,
            max_epochs=1,
        )
        trainer.fit(
            module,
            datamodule=TrajectoryData(make_case(), batch_size=2, workers=0, seed=17),
        )
        self.assertTrue((self.directory / "checkpoints" / "last.ckpt").is_file())
        logs = list((self.directory / "logs").glob("version_*/metrics.csv"))
        self.assertEqual(len(logs), 1)
        self.assertIn("train/task_per_step", logs[0].read_text(encoding="utf-8"))
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged raw bytes")

    def test_worker_rejects_result_outside_configured_artifact(self):
        """This test aims to verify that test workers reject result overrides outside their artifact root.

        Test ID: TOP12
        Given: A configured run and a requested test result in its sibling raw folder.
        When: Dispatch the test worker.
        Expect: ValueError occurs before run verification or source loading and creates no raw result.
        Why: A worker command must not bypass the coordinator's output confinement.
        """
        output = self.raw / "worker-result.json"
        with (
            patch.object(workers, "load_experiment", return_value=self.settings),
            patch.object(workers, "verify_run") as verify,
            patch.object(workers, "_load_case") as load,
        ):
            with self.assertRaisesRegex(ValueError, "inside output root"):
                workers._worker("test", self.directory, output=output)
        verify.assert_not_called()
        load.assert_not_called()
        self.assertFalse(output.exists())

    def test_worker_rejects_unrelated_stage_directory(self):
        """This test aims to verify that worker stage directories must match the saved run.

        Test ID: TOP13
        Given: Valid settings for one run but an unrelated raw directory argument.
        When: Dispatch the fit worker.
        Expect: ValueError identifies the configured directory before run verification or data access.
        Why: Stage selection must not grant an output override to another directory.
        """
        with (
            patch.object(workers, "load_experiment", return_value=self.settings),
            patch.object(workers, "verify_run") as verify,
            patch.object(workers, "_load_case") as load,
        ):
            with self.assertRaisesRegex(ValueError, "run directory must match"):
                workers._worker("fit", self.raw)
        verify.assert_not_called()
        load.assert_not_called()

    def test_worker_accepts_result_inside_configured_artifact(self):
        """This test aims to verify that test worker results retain their valid configured destination.

        Test ID: TOP14
        Given: A result path inside the run and captured worker-stage dependencies.
        When: Dispatch the test worker.
        Expect: The test stage receives that exact absolute path.
        Why: Confinement must preserve the coordinator's ordinary result handoff.
        """
        output = self.directory / "worker-result.json"
        with (
            patch.object(workers, "load_experiment", return_value=self.settings),
            patch.object(workers, "verify_run"),
            patch.object(workers, "_load_case", return_value=object()),
            patch.object(workers, "_normalization_scale", return_value=None),
            patch.object(workers, "_model", return_value=object()),
            patch.object(workers, "_test_worker") as test,
        ):
            workers._worker("test", self.directory, output=output)
        self.assertEqual(test.call_args.args[4], output)

    def test_worker_rejects_shared_result_inode_inside_artifact(self):
        """This test aims to verify that an artifact-local worker result cannot alias raw bytes.

        Test ID: TOP20
        Given: A result inside the artifact root, outside the run, hardlinked to a raw sentinel.
        When: Dispatch the test worker with that result override.
        Expect: ValueError occurs before data loading and preserves the sentinel.
        Why: Staying inside the root by pathname does not establish ownership of an existing inode.
        """
        output = self.artifact / "worker-result.json"
        output.hardlink_to(self.sentinel)
        with (
            patch.object(workers, "load_experiment", return_value=self.settings),
            patch.object(workers, "verify_run") as verify,
            patch.object(workers, "_load_case") as load,
        ):
            with self.assertRaisesRegex(ValueError, "hard links"):
                workers._worker("test", self.directory, output=output)
        verify.assert_not_called()
        load.assert_not_called()
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged raw bytes")

    def test_run_rejects_unsafe_tree_before_status_or_data_writes(self):
        """This test aims to verify that run entry rejects unsafe saved subtrees before mutation.

        Test ID: TOP15
        Given: A resumed run whose nested checkpoint shares a raw sentinel inode.
        When: Start the experiment with preparation and status writes captured.
        Expect: ValueError occurs before locking preparation, loading data or changing status.
        Why: A late artifact check would allow earlier stage mutations in an unsafe run.
        """
        checkpoints = self.directory / "checkpoints"
        checkpoints.mkdir()
        (checkpoints / "last.ckpt").hardlink_to(self.sentinel)
        with (
            patch.object(execution, "_settings", return_value=self.settings),
            patch.object(execution, "_preparation_lock") as lock,
            patch.object(execution, "_load_case") as load,
            patch.object(execution, "set_status") as status,
        ):
            with self.assertRaisesRegex(ValueError, "hard links"):
                execution.run_experiment(self.config_path, 0, resume=True)
        lock.assert_not_called()
        load.assert_not_called()
        status.assert_not_called()
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged raw bytes")

    def test_pretraining_rejects_stage_alias_before_status_write(self):
        """This test aims to verify that pretraining cannot redirect stage status writes.

        Test ID: TOP16
        Given: The run pretraining directory links to an external raw stage folder.
        When: Begin or resume pretraining.
        Expect: ValueError occurs before reading stage status or writing a transition.
        Why: Transport checkpoints and stage metadata must belong to the selected run.
        """
        stage = self.raw / "pretraining-stage"
        stage.mkdir()
        (stage / "run.json").write_text('{"status": "created"}', encoding="utf-8")
        (self.directory / "pretraining").symlink_to(stage, target_is_directory=True)
        with patch.object(execution, "set_status") as status:
            with self.assertRaisesRegex(ValueError, "symbolic link"):
                execution._pretrain(self.settings, self.directory, resume=True)
        status.assert_not_called()
        self.assertEqual(
            (stage / "run.json").read_text(encoding="utf-8"), '{"status": "created"}'
        )

    def test_coordinator_test_handoff_uses_run_local_temporary_directory(self):
        """This test aims to verify that coordinator test handoff stays inside the run.

        Test ID: TOP17
        Given: A completed fit and a captured test worker writing a small result.
        When: Execute the remaining experiment stages.
        Expect: The result temporary directory is inside the run and removed after reading.
        Why: Workers need no system-temporary output escape to return scalar metrics.
        """
        settings = deepcopy(self.settings)
        settings["pretraining"]["enabled"] = False
        outputs = []

        def launch(directory, stage, **kwargs):
            if stage == "test":
                output = kwargs["output"]
                self.assertEqual(output.parent.parent, self.directory)
                outputs.append(output)
                output.write_text('{"metrics": {"test/error": 0.25}}', encoding="utf-8")

        checkpoint = self.directory / "checkpoints" / "last.ckpt"
        with (
            patch.object(execution, "_launch", side_effect=launch),
            patch.object(execution, "_loss_plot"),
            patch.object(execution, "_checkpoint", return_value=checkpoint),
        ):
            result = execution._execute(settings, self.directory, resume=False)
        self.assertEqual(result["test"], {"test/error": 0.25})
        self.assertEqual(len(outputs), 1)
        self.assertFalse(outputs[0].parent.exists())

    def test_preparation_lock_rejects_directory_alias(self):
        """This test aims to verify that preparation locking rejects an aliased output directory.

        Test ID: TOP18
        Given: A preparation path symlink to raw data.
        When: Enter the preparation lock.
        Expect: ValueError occurs before creating a sibling lock file.
        Why: Resolving away the alias would conceal an output escape before data preparation.
        """
        preparation = self.root / "aliased-preparation"
        preparation.symlink_to(self.raw, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            with runtime._preparation_lock(preparation):
                self.fail("an aliased preparation was locked")
        self.assertFalse((self.root / ".aliased-preparation.datum.lock").exists())

    def test_preparation_lock_does_not_open_unrelated_shared_lock_file(self):
        """This test aims to verify that directory locking never opens a sibling lock file.

        Test ID: TOP19
        Given: A sibling file named after the preparation shares a raw sentinel inode.
        When: Acquire that preparation lock.
        Expect: Directory locking succeeds without changing the sibling file or raw bytes.
        Why: A parent-directory descriptor avoids creating or opening artifacts outside the destination.
        """
        lock = self.artifact.parent / f".{self.artifact.name}.datum.lock"
        lock.hardlink_to(self.sentinel)
        with runtime._preparation_lock(self.artifact):
            self.assertEqual(lock.stat().st_nlink, 2)
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged raw bytes")

    def test_preparation_lock_creates_no_sibling_artifact(self):
        """This test aims to verify that preparation locking does not create output files or its destination.

        Test ID: TOP24
        Given: An absent preparation beneath an existing parent directory.
        When: Acquire and release its preparation lock.
        Expect: Parent entries remain identical and the preparation stays absent.
        Why: Coordination must preserve exclusive-new-destination creation without sibling lock artifacts.
        """
        preparation = self.root / "new-preparation"
        before = set(self.root.iterdir())
        with runtime._preparation_lock(preparation):
            self.assertFalse(preparation.exists())
        self.assertEqual(set(self.root.iterdir()), before)

    def test_sibling_preparations_serialize_across_processes(self):
        """This test aims to verify that sibling preparation locks coordinate separate processes.

        Test ID: TOP25
        Given: The parent process holds one preparation lock and a child requests its sibling's lock.
        When: Wait for the child's request, then release the parent lock.
        Expect: The child enters only after release and exits successfully.
        Why: Parent-directory locking must provide real process exclusion for shared preparation work.
        """
        child_code = (
            "from pathlib import Path\n"
            "import sys\n"
            "from operatorbench.experiments.runtime import _preparation_lock\n"
            "print('waiting', flush=True)\n"
            "with _preparation_lock(Path(sys.argv[1])):\n"
            "    print('acquired', flush=True)\n"
        )
        child = None
        try:
            with runtime._preparation_lock(self.root / "first-preparation"):
                child = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        child_code,
                        str(self.root / "second-preparation"),
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                ready, _, _ = select.select([child.stdout], [], [], 30)
                self.assertTrue(ready, "child did not reach the lock request")
                self.assertEqual(child.stdout.readline().strip(), "waiting")
                ready, _, _ = select.select([child.stdout], [], [], 0.2)
                self.assertFalse(
                    ready,
                    "child entered a sibling preparation while the parent held its lock",
                )
            stdout, stderr = child.communicate(timeout=30)
            self.assertEqual(child.returncode, 0, stderr)
            self.assertEqual(stdout.strip(), "acquired")
        finally:
            if child is not None and child.poll() is None:
                child.kill()
                child.communicate(timeout=30)

    def test_preparation_lock_releases_after_exception(self):
        """This test aims to verify that exceptional preparation exits release the directory lock.

        Test ID: TOP26
        Given: A preparation body that raises a deliberate RuntimeError.
        When: Exit it and attempt an independent nonblocking lock on the same parent directory.
        Expect: The exception propagates and the new descriptor acquires the lock immediately.
        Why: Failed generation must not retain coordination locks after cleanup.
        """
        with self.assertRaisesRegex(RuntimeError, "deliberate preparation failure"):
            with runtime._preparation_lock(self.root / "new-preparation"):
                raise RuntimeError("deliberate preparation failure")
        descriptor = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)

    def test_comparison_directory_rejects_nested_output_alias(self):
        """This test aims to verify that named comparison setup checks nested renderer directories.

        Test ID: TOP21
        Given: A normal campaign containing a fold GIF directory symlink to raw data.
        When: Resolve the campaign's managed comparison directory.
        Expect: ValueError rejects the nested alias and raw contents remain unchanged.
        Why: Checking only the named campaign folder misses later renderer destinations.
        """
        fold = self.artifact / "comparisons" / "campaign" / "fold-0"
        fold.mkdir(parents=True)
        (fold / "gifs").symlink_to(self.raw, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            runtime._comparison_directory(self.artifact, "campaign")
        self.assertEqual(set(self.raw.iterdir()), {self.sentinel})

    def test_comparison_directory_rejects_shared_nested_metric(self):
        """This test aims to verify that comparison setup rejects hardlinked report files.

        Test ID: TOP22
        Given: A campaign evaluation CSV shares a raw sentinel inode.
        When: Resolve its managed comparison directory.
        Expect: ValueError identifies the hard link and preserves the raw bytes.
        Why: Existing report files need inode ownership checks before any report is replaced.
        """
        report = self.artifact / "comparisons" / "campaign" / "evaluation"
        report.mkdir(parents=True)
        (report / "metrics.csv").hardlink_to(self.sentinel)
        with self.assertRaisesRegex(ValueError, "hard links"):
            runtime._comparison_directory(self.artifact, "campaign")
        self.assertEqual(self.sentinel.read_bytes(), b"unchanged raw bytes")

    def test_comparison_directory_rejects_explicit_preparation_alias(self):
        """This test aims to verify that comparison setup retains the declared path for alias checks.

        Test ID: TOP23
        Given: An explicit preparation path symlink to another ordinary directory.
        When: Resolve a new comparison beneath the supplied alias.
        Expect: ValueError rejects the alias before creating comparison directories.
        Why: Resolving the preparation first would erase the evidence of an output redirect.
        """
        alias = self.root / "preparation-alias"
        alias.symlink_to(self.artifact, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            runtime._comparison_directory(alias, "campaign")
        self.assertFalse((self.artifact / "comparisons").exists())


if __name__ == "__main__":
    unittest.main()
