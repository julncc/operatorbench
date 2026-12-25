"""Check exact run snapshots for real generated and official Well cases."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from operatorbench.experiments.experiment_files import (
    create_pretraining,
    create_run,
    set_status,
    verify_run,
)

from test_training_sources import h5py, source_case


def settings_for(case):
    """Build a resolved selection using the source's validated snapshot declarations."""
    return {
        "data": {
            "workers": 1,
            "cases": [
                {
                    "name": case.name,
                    "artifact_path": str(case.path),
                    "source": deepcopy(case.snapshot["source"]),
                    "split": deepcopy(case.snapshot["split"]),
                    "task": deepcopy(case.snapshot["task"]),
                    "folds": [0],
                }
            ],
        },
        "training": {"normalization": "none"},
        "run": {
            "name": "source-run",
            "seed": 17,
            "case": case.name,
            "fold": 0,
            "test_checkpoint": "last",
        },
    }


class ExperimentSourceFilesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def create(self, case, *, snapshot=None, settings=None):
        return create_run(
            settings_for(case) if settings is None else settings,
            architecture={"model": "fno", "hidden_channels": 2},
            data_snapshot=case.snapshot if snapshot is None else snapshot,
        )

    def test_generated_snapshot_is_saved_and_hashed_exactly(self):
        """This test aims to verify that create_run saves the exact generated data snapshot.

        Test ID: ESF01
        Given: A real prepared generated case with explicit role identities and layout.
        When: Create its experiment run and read data.json and run.json.
        Expect: The snapshot equals the supplied object and its saved bytes match data_sha256.
        Why: Resume requires the exact source, task and membership used for training.
        """
        case = source_case(self.root)
        run = self.create(case)
        self.assertEqual(json.loads((run / "data.json").read_text()), case.snapshot)
        metadata = json.loads((run / "run.json").read_text())
        self.assertEqual(
            metadata["data_sha256"],
            hashlib.sha256((run / "data.json").read_bytes()).hexdigest(),
        )
        verify_run(run, settings_for(case))

    def test_generated_snapshot_retains_preparation_hashes(self):
        """This test aims to verify that create_run retains generated preparation checksums.

        Test ID: ESF02
        Given: A generated preparation with its four saved manifest and split files.
        When: Create a run and inspect preparation_sha256.
        Expect: Every saved checksum matches its corresponding real preparation file.
        Why: The new shared snapshot must retain existing generated replay protection.
        """
        case = source_case(self.root)
        metadata = json.loads((self.create(case) / "run.json").read_text())
        names = ("preparation.json", "split.csv", "folds.csv", "data/manifest.json")
        self.assertEqual(set(metadata["preparation_sha256"]), set(names))
        for name in names:
            self.assertEqual(
                metadata["preparation_sha256"][name],
                hashlib.sha256((case.path / name).read_bytes()).hexdigest(),
            )

    @unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
    def test_well_run_uses_outputs_without_touching_raw_files(self):
        """This test aims to verify that create_run separates Well outputs from its raw collection.

        Test ID: ESF03
        Given: Real official Well files and an independent artifact directory.
        When: Create and verify the Well experiment run.
        Expect: The run is under artifacts/runs, has no generated hashes, and raw bytes are unchanged.
        Why: External collections must remain usable without fabricated generated preparations.
        """
        case = source_case(self.root, well=True)
        raw = self.root / "raw"
        before = {
            str(path.relative_to(raw)): path.read_bytes()
            for path in raw.rglob("*")
            if path.is_file()
        }
        run = self.create(case)
        self.assertEqual(run, self.root / "artifacts" / "runs" / "source-run")
        metadata = json.loads((run / "run.json").read_text())
        self.assertNotIn("preparation_sha256", metadata)
        self.assertNotIn("preparation", metadata)
        after = {
            str(path.relative_to(raw)): path.read_bytes()
            for path in raw.rglob("*")
            if path.is_file()
        }
        self.assertEqual(after, before)
        verify_run(run, settings_for(case))

    def test_changed_snapshot_is_rejected_on_resume(self):
        """This test aims to verify that verify_run rejects changed data.json bytes.

        Test ID: ESF04
        Given: A run whose data.json is modified after its checksum was saved.
        When: Verify the run for resume.
        Expect: A ValueError identifies changed data.json.
        Why: Training must not silently resume with different declared membership.
        """
        case = source_case(self.root)
        run = self.create(case)
        with (run / "data.json").open("a") as file:
            file.write("\n")
        with self.assertRaisesRegex(ValueError, "data.json has changed"):
            verify_run(run, settings_for(case))

    def test_snapshot_symlink_is_rejected_on_resume(self):
        """This test aims to verify that verify_run rejects a symbolic-link data.json.

        Test ID: ESF05
        Given: An unchanged snapshot moved outside the run and replaced with a symlink.
        When: Verify the run for resume.
        Expect: A ValueError requires data.json to be a local file.
        Why: Matching bytes do not authorize redirecting a run's metadata through a link.
        """
        case = source_case(self.root)
        run = self.create(case)
        target = self.root / "other.json"
        (run / "data.json").rename(target)
        (run / "data.json").symlink_to(target)
        with self.assertRaisesRegex(ValueError, "data.json must be a local file"):
            verify_run(run, settings_for(case))

    def test_snapshot_task_must_match_selected_case(self):
        """This test aims to verify that create_run rejects a mismatched snapshot task.

        Test ID: ESF06
        Given: A valid case and a snapshot declaring a different context length.
        When: Attempt to create the run.
        Expect: A ValueError occurs before its runs directory is created.
        Why: Saved forecasting semantics must describe the selected experiment.
        """
        case = source_case(self.root)
        snapshot = deepcopy(case.snapshot)
        snapshot["task"]["history"] = 2
        with self.assertRaises(ValueError):
            self.create(case, snapshot=snapshot)
        self.assertFalse((case.path / "runs").exists())

    def test_snapshot_source_must_match_selected_case(self):
        """This test aims to verify that create_run rejects a mismatched snapshot source.

        Test ID: ESF07
        Given: A generated case and a snapshot declaring another generation seed.
        When: Attempt to create the run.
        Expect: A ValueError occurs before its runs directory is created.
        Why: Source identity must not be changed while retaining the current settings.
        """
        case = source_case(self.root)
        snapshot = deepcopy(case.snapshot)
        snapshot["source"]["generation_seed"] += 1
        with self.assertRaises(ValueError):
            self.create(case, snapshot=snapshot)
        self.assertFalse((case.path / "runs").exists())

    def test_snapshot_fold_must_match_run_selection(self):
        """This test aims to verify that create_run rejects a mismatched snapshot fold.

        Test ID: ESF08
        Given: Run fold zero and a snapshot declaring fold one.
        When: Attempt to create the run.
        Expect: A ValueError occurs before publication.
        Why: The saved membership must belong to the assignment selected by the run.
        """
        case = source_case(self.root)
        snapshot = deepcopy(case.snapshot)
        snapshot["fold"] = 1
        with self.assertRaises(ValueError):
            self.create(case, snapshot=snapshot)
        self.assertFalse((case.path / "runs").exists())

    @unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
    def test_external_run_can_own_a_pretraining_stage(self):
        """This test aims to verify that create_pretraining recognizes any snapshot-backed run.

        Test ID: ESF09
        Given: A running Well experiment with data_sha256 and no generated preparation hashes.
        When: Create its pretraining stage metadata.
        Expect: A separate pretraining/run.json is created in status created.
        Why: Run-stage identity must not depend on which source provider supplied records.
        """
        case = source_case(self.root, well=True)
        run = self.create(case)
        set_status(run, "running")
        stage = create_pretraining(run)
        self.assertEqual(stage, run / "pretraining")
        self.assertEqual(
            json.loads((stage / "run.json").read_text())["status"], "created"
        )

    @unittest.skipIf(h5py is None, "Optional h5py is needed for local Well fixtures")
    def test_output_symlink_cannot_redirect_writes_into_raw_collection(self):
        """This test aims to verify that create_run rejects aliased raw/output overlap.

        Test ID: ESF10
        Given: An artifact child path under a symlink pointing into the raw Well directory.
        When: Create a run directly with that output declaration and a valid source snapshot.
        Expect: A ValueError reports overlap and no child directory is created in raw data.
        Why: Direct callers must not be able to write experiment artifacts into the collection.
        """
        case = source_case(self.root, well=True)
        alias = self.root / "alias"
        alias.symlink_to(self.root / "raw", target_is_directory=True)
        settings = settings_for(case)
        settings["data"]["cases"][0]["artifact_path"] = str(alias / "new-output")
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            self.create(case, settings=settings)
        self.assertFalse((self.root / "raw" / "new-output").exists())


if __name__ == "__main__":
    unittest.main()
