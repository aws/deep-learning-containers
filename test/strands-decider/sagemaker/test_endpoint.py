"""A strands-decider model deploys as a SageMaker real-time endpoint from ModelDataUrl and answers.

One v1 and one v2 model. SageMaker extracts the model tarball (the checkpoint folder, and for v1 base/, the
base model) into a read-only /opt/ml/model, runs `docker run IMAGE serve`, and waits for GET /ping, which the
image answers only after loading the model and warming up. HF_HUB_OFFLINE=1 is the image default, so an
answer can only come from the staged model.
"""

import base64
import json
import logging
import struct
import zlib

import pytest
from sagemaker.core.resources import Endpoint, EndpointConfig, Model
from sagemaker.core.shapes import ContainerDefinition, ProductionVariant
from test_utils import random_suffix_name
from test_utils.constants import INFERENCE_AMI_VERSION_CU12, SAGEMAKER_ROLE
from test_utils.instance_capacity import (
    build_instance_pools,
    log_capacity_placement,
    ml_reservation_config,
)

LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO)

# The v1 Qwen3.5 2B, and the v2 Gemma 4 E2B: a v2 checkpoint (decision_config.json, no base/), which also takes
# images.
MODELS = ["strands-decider-2B-qwen3.5-v1-2610", "strands-decider-E2B-gemma4-v2-2611"]
# SageMaker falls back down this ladder when a type has no capacity. The models need ~5 and ~10 GB of GPU
# memory, so every rung fits them: the g6 sizes (one L4), one L40S, one A10G.
INSTANCE_TYPES = [
    "ml.g6.xlarge",
    "ml.g6.2xlarge",
    "ml.g6.4xlarge",
    "ml.g6e.xlarge",
    "ml.g5.2xlarge",
]
# Model load plus the warm-up (about 70 s on the Qwen3.5 models).
STARTUP_HEALTH_CHECK_TIMEOUT = 900
# SageMaker retries a dry pool for a while before it falls back or fails.
DEPLOY_TIMEOUT = 3600

REQUEST = {
    "state": "Help! My payouts have been failing for 3 days and nobody answers my emails!",
    "questions": {
        "is_urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
        "department": {
            "type": "choice",
            "instructions": "Route it.",
            "criteria": {
                "billing": "money, payouts, invoices",
                "technical": "bugs",
                "sales": "pricing",
            },
        },
    },
}


def _cleanup(resources):
    """Best-effort delete: a leaked endpoint keeps billing, so this runs even when a test fails."""
    for resource in resources:
        if resource is None:
            continue
        try:
            resource.delete()
        except Exception as e:
            LOGGER.warning(f"Cleanup {type(resource).__name__} failed: {e}")


@pytest.fixture(scope="module", params=MODELS)
def model_name(request):
    return request.param


@pytest.fixture(scope="module")
def endpoint(aws_session, image_uri, model_name):
    name = random_suffix_name("strands-decider", 50)
    model_data_url = f"s3://dlc-cicd-models/strands-decider-models/{model_name}.tar.gz"
    model = endpoint_config = endpoint = None
    try:
        model = Model.create(
            model_name=name,
            primary_container=ContainerDefinition(
                image=image_uri,
                model_data_url=model_data_url,
                # No DECIDER_CHECKPOINT: the image finds the checkpoint in /opt/ml/model.
            ),
            execution_role_arn=aws_session.resolve_role_arn(SAGEMAKER_ROLE),
        )
        endpoint_config = EndpointConfig.create(
            endpoint_config_name=name,
            production_variants=[
                ProductionVariant(
                    variant_name="AllTraffic",
                    model_name=name,
                    initial_instance_count=1,
                    instance_pools=build_instance_pools(INSTANCE_TYPES),
                    capacity_reservation_config=ml_reservation_config(INSTANCE_TYPES),
                    # The torch wheels bring CUDA 12.8: the CU12 (driver 550) AMI.
                    inference_ami_version=INFERENCE_AMI_VERSION_CU12,
                    container_startup_health_check_timeout_in_seconds=STARTUP_HEALTH_CHECK_TIMEOUT,
                ),
            ],
        )
        LOGGER.info(f"Deploying {name} with {image_uri} and {model_data_url}")
        endpoint = Endpoint.create(endpoint_name=name, endpoint_config_name=name)
        endpoint.wait_for_status("InService", timeout=DEPLOY_TIMEOUT)
        log_capacity_placement(endpoint, name)
        yield endpoint
    finally:
        _cleanup([endpoint, endpoint_config, model])


def _invoke(endpoint, request: dict) -> dict:
    result = endpoint.invoke(body=json.dumps(request), content_type="application/json")
    body = json.loads(result.body.read())
    LOGGER.info(f"Response: {body}")
    return body


def _png(rgb: tuple[int, int, int], size: int = 64) -> str:
    """A plain RGB square as a base64 PNG, written without an imaging library."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    row = b"\x00" + bytes(rgb) * size
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * size))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()


def test_endpoint_answers_from_the_staged_model(endpoint, model_name):
    body = _invoke(endpoint, REQUEST)

    assert body["model"] == model_name
    answers = body["answers"]
    # An urgent payout failure reads as urgent, and routes to billing or technical, on every published model
    # (0.86 on the v1 2B; the GPU suite checks the same text on every v1 and v2 model).
    assert answers["is_urgent"]["noul"] > 0.6
    assert answers["department"]["choice"] in ("billing", "technical")
    assert sum(answers["department"]["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


def test_a_v2_endpoint_answers_with_an_image(endpoint, model_name):
    # v2 checkpoints take images; serving them needs the image's Pillow and torchvision on the endpoint too.
    if "-v2-" not in model_name:
        pytest.skip("a v1 checkpoint, served text only")
    body = _invoke(
        endpoint,
        {
            "state": "A photo the customer attached to the return request.",
            "images": [_png((200, 30, 30))],
            "questions": {"q": {"type": "noul", "instructions": "Is the photo mostly red?"}},
        },
    )
    assert body["model"] == model_name
    assert 0.0 <= body["answers"]["q"]["noul"] <= 1.0
