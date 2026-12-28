from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.run_publication_jobs import (
    available_bytes,
    completed_artifact,
    frozen_executable_path,
    job_identity,
    load_jobs,
    run_jobs,
)


class PublicationJobRunnerTests(unittest.TestCase):
    def test_available_bytes_uses_guarded_filesystem(self) -> None:
        with patch(
            "scripts.run_publication_jobs.shutil.disk_usage",
            return_value=SimpleNamespace(free=40),
        ) as disk_usage:
            self.assertEqual(available_bytes(Path("/mnt/c")), 40)
            disk_usage.assert_called_once_with(Path("/mnt/c"))

    def test_output_disk_guard_uses_each_jobs_output_filesystem(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "mounted-cell" / "Variant_A"
            output.parent.mkdir()
            jobs = root / "jobs.json"
            status = root / "status.json"
            jobs.write_text(
                json.dumps(
                    {
                        "job_count": 1,
                        "jobs": [
                            {
                                "dataset_id": "d",
                                "cell_id": "c",
                                "head": "A",
                                "command": ["/bin/true", "--output-dir", str(output)],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with patch("scripts.run_publication_jobs.available_bytes", return_value=0) as free:
                result = run_jobs(
                    jobs,
                    status,
                    root / "logs",
                    minimum_output_free_gib=10,
                )
            self.assertEqual(result["status"], "stopped_low_output_disk_space")
            self.assertEqual(result["disk_guard_path"], str(output.parent))
            free.assert_called_once_with(output.parent)

    def test_low_disk_waits_and_resumes_without_repeating_completed_job(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "output"
            jobs = root / "jobs.json"
            status = root / "status.json"
            jobs.write_text(
                json.dumps({
                    "job_count": 1,
                    "jobs": [{
                        "dataset_id": "d",
                        "cell_id": "c",
                        "head": "A",
                        "command": ["/bin/true", "--output-dir", str(output)],
                    }],
                }),
                encoding="utf-8",
            )
            with (
                patch("scripts.run_publication_jobs.available_bytes", side_effect=[0, 11 * 1024**3]),
                patch("scripts.run_publication_jobs.time.sleep") as pause,
                patch("scripts.run_publication_jobs.require_tensorflow_gpu"),
                patch("scripts.run_publication_jobs.tensorflow_gpu_environment", return_value={}),
                patch("scripts.run_publication_jobs.completed_artifact", side_effect=[None, output / "artifacts_summary.json"]),
            ):
                result = run_jobs(
                    jobs, status, root / "logs",
                    disk_guard_path=root,
                    minimum_free_gib=5,
                    wait_for_disk_space=True,
                    disk_retry_seconds=0.01,
                    resume_margin_gib=5,
                )
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["completed_jobs"], 1)
            pause.assert_called_once_with(0.01)

    def test_output_disk_waits_for_resume_margin(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "mounted-cell" / "Variant_A"
            output.parent.mkdir()
            jobs = root / "jobs.json"
            status = root / "status.json"
            jobs.write_text(
                json.dumps({
                    "job_count": 1,
                    "jobs": [{
                        "dataset_id": "d",
                        "cell_id": "c",
                        "head": "A",
                        "command": ["/bin/true", "--output-dir", str(output)],
                    }],
                }),
                encoding="utf-8",
            )
            with (
                patch("scripts.run_publication_jobs.available_bytes", side_effect=[0, 14 * 1024**3]),
                patch("scripts.run_publication_jobs.time.sleep") as pause,
                patch("scripts.run_publication_jobs.require_tensorflow_gpu"),
                patch("scripts.run_publication_jobs.tensorflow_gpu_environment", return_value={}),
                patch("scripts.run_publication_jobs.completed_artifact", side_effect=[None, output / "artifacts_summary.json"]),
            ):
                result = run_jobs(
                    jobs, status, root / "logs",
                    minimum_output_free_gib=8,
                    wait_for_disk_space=True,
                    disk_retry_seconds=0.01,
                    resume_margin_gib=5,
                )
            self.assertEqual(result["status"], "completed")
            pause.assert_called_once_with(0.01)

    def test_frozen_executable_path_preserves_virtualenv_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            target = root / "python-system"
            target.touch()
            launcher = root / "venv" / "bin" / "python"
            launcher.parent.mkdir(parents=True)
            launcher.symlink_to(target)

            normalized = frozen_executable_path(str(launcher), root)

            self.assertEqual(normalized, launcher)
            self.assertTrue(normalized.is_symlink())
            self.assertNotEqual(normalized, target)

    def test_completed_validation_artifact_is_detected_without_test_access(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "output"
            output.mkdir()
            job = {
                "dataset_id": "architecture",
                "cell_id": "architecture__real_only",
                "head": "A",
                "command": [
                    "/bin/true",
                    "runner.py",
                    "--output-dir",
                    str(output),
                    "--defer-test-evaluation",
                ],
            }
            (output / "artifacts_summary.json").write_text(
                json.dumps(
                    {
                        "interrupted": False,
                        "variant_name": "A",
                        "output_dir": str(output),
                        "validation_metrics": {"available": True},
                        "test_metrics": {"available": False},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(completed_artifact(job), output / "artifacts_summary.json")

    def test_interrupted_artifact_is_not_complete(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output = root / "output"
            output.mkdir()
            job = {
                "dataset_id": "generalist",
                "cell_id": "generalist__real_only",
                "head": "A",
                "command": ["/bin/true", "--output-dir", str(output)],
            }
            (output / "artifacts_summary.json").write_text(
                json.dumps(
                    {
                        "interrupted": True,
                        "variant_name": "A",
                        "output_dir": str(output),
                        "validation_metrics": {"available": True},
                        "test_metrics": {"available": False},
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNone(completed_artifact(job))

    def test_job_list_rejects_duplicate_identities(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "jobs.json"
            job = {
                "dataset_id": "d",
                "cell_id": "c",
                "head": "A",
                "command": ["/bin/true", "--output-dir", "/tmp/x"],
            }
            path.write_text(json.dumps({"job_count": 2, "jobs": [job, job]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_jobs(path)
            self.assertEqual(job_identity(job), job_identity(dict(job)))


if __name__ == "__main__":
    unittest.main()
