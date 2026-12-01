"""Verify MLflow tracking on the SageMaker target.

The SageMaker image adds uv.lock's sagemaker group: mlflow-skinny, the MLflow tracking
client that Miles' --use-mlflow logs through, and sagemaker-mlflow, the plugin that takes
a SageMaker managed MLflow tracking server's ARN as the tracking URI and signs each
request to it with SigV4. The EC2 image mirrors the upstream Miles image, which ships
neither.
"""

import os
from importlib import metadata

import pytest

# The test workflow sets MILES_IMAGE_TARGET from the config's build target.
pytestmark = pytest.mark.skipif(
    os.environ.get("MILES_IMAGE_TARGET") != "sagemaker", reason="SageMaker target only"
)

TRACKING_SERVER_ARN = "arn:aws:sagemaker:us-west-2:111122223333:mlflow-tracking-server/miles"


def test_mlflow_logs_a_run(tmp_path, monkeypatch):
    """The calls Miles' --use-mlflow makes, against a local store."""
    import mlflow

    # Jobs log to a tracking server. Offline, log to a local file store instead: the
    # image has no database backend, and MLflow keeps the file store behind an opt-in.
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    mlflow.set_experiment("miles")
    with mlflow.start_run(run_name="grpo", tags={"rank": "0"}) as run:
        mlflow.log_params({"framework": "miles"})
        mlflow.log_metrics({"loss": 0.5}, step=1)
    logged = mlflow.MlflowClient().get_run(run.info.run_id)
    assert logged.info.run_name == "grpo"
    assert logged.data.tags["rank"] == "0"
    assert logged.data.params == {"framework": "miles"}
    assert logged.data.metrics == {"loss": 0.5}


@pytest.mark.parametrize(
    "group",
    [
        "mlflow.tracking_store",
        "mlflow.request_auth_provider",
        "mlflow.request_header_provider",
        "mlflow.model_registry_store",
    ],
)
def test_sagemaker_mlflow_plugin_loads(group):
    (entry_point,) = metadata.entry_points(group=group, name="arn")
    assert entry_point.dist.name == "sagemaker-mlflow"
    entry_point.load()


def test_tracking_server_arn_resolves_to_signed_regional_endpoint():
    (entry_point,) = metadata.entry_points(group="mlflow.tracking_store", name="arn")
    host_creds = entry_point.load()(TRACKING_SERVER_ARN, None).get_host_creds()
    assert host_creds.host == "https://us-west-2.experiments.sagemaker.aws"
    # auth="arn" sends every request through the plugin's SigV4 request auth provider.
    assert host_creds.auth == "arn"
