"""Verify the Ray files the Dockerfile removes stay removed."""

import os

import ray

RAY_DIR = os.path.dirname(ray.__file__)


def test_ray_dist_jar_removed():
    """ray_dist.jar serves Ray Java workers only; its bundled Java deps carry CVEs."""
    jars_dir = os.path.join(RAY_DIR, "jars")
    jars = (
        [f for f in os.listdir(jars_dir) if f.endswith(".jar")] if os.path.isdir(jars_dir) else []
    )
    assert not jars, jars


def test_runtime_env_agent_thirdparty_files_emptied():
    """The agent's bundled deps load ahead of site-packages, so the folder must stay empty."""
    agent_libs = os.path.join(RAY_DIR, "_private", "runtime_env", "agent", "thirdparty_files")
    assert os.listdir(agent_libs) == []
