"""Verify key Python packages import successfully."""

import importlib

import pytest

PACKAGES = [
    "ray",
    "ray.train",
    "ray.tune",
    "ray.data",
    "torch",
    "torchvision",
    "pytorch_lightning",
    "transformers",
    "datasets",
    "accelerate",
    "deepspeed",
    "aiohttp_cors",  # ships only with ray[default] (dashboard + job server)
    "boto3",
    "yaml",
]


@pytest.mark.parametrize("pkg", PACKAGES)
def test_import(pkg):
    importlib.import_module(pkg)


def test_job_submission_client_importable():
    """ray[default] provides the job-submission API that `ray job submit` uses."""
    from ray.job_submission import JobSubmissionClient  # noqa: F401


def test_ray_serve_absent():
    """Training-scoped image: ray[serve] must not be installed (ray.serve deps missing)."""
    with pytest.raises(ImportError):
        import ray.serve  # noqa: F401


def test_ray_dist_jar_removed():
    """ray_dist.jar serves Ray Java workers only; its shaded jars carry CVEs."""
    import os

    import ray

    jars_dir = os.path.join(os.path.dirname(ray.__file__), "jars")
    jars = (
        [f for f in os.listdir(jars_dir) if f.endswith(".jar")] if os.path.isdir(jars_dir) else []
    )
    assert not jars, jars


def test_runtime_env_agent_thirdparty_files_emptied():
    """The agent's private dep set shadows site-packages, so it must stay empty."""
    import os

    import ray

    agent_libs = os.path.join(
        os.path.dirname(ray.__file__), "_private", "runtime_env", "agent", "thirdparty_files"
    )
    assert os.listdir(agent_libs) == []
