"""Shared fixtures for the SGLang DLC SageMaker endpoint tests (SageMaker SDK v3)."""

import logging

import pytest
from sagemaker.core.resources import Endpoint, EndpointConfig, Model
from sagemaker.core.shapes import ContainerDefinition, ProductionVariant
from test_utils import clean_string, random_suffix_name
from test_utils.constants import INFERENCE_AMI_VERSION, SAGEMAKER_ROLE
from test_utils.huggingface_helper import get_hf_token
from test_utils.instance_capacity import (
    build_instance_pools,
    log_capacity_placement,
    ml_reservation_config,
)

# To enable debugging, change logging.INFO to logging.DEBUG
LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO)


@pytest.fixture(scope="function")
def model_id(request):
    return request.param


@pytest.fixture(scope="function")
def instance_type(request):
    return request.param


@pytest.fixture(scope="function")
def startup_timeout(request):
    """Seconds SageMaker waits for the first /ping 200, which covers model download and load."""
    return getattr(request, "param", 600)


def _cleanup(resources):
    """Best-effort delete for a list of v3 resource objects (None-safe)."""
    for resource in resources:
        if resource is None:
            continue
        try:
            resource.delete()
        except Exception as e:
            LOGGER.warning(f"Cleanup {type(resource).__name__} failed: {e}")


@pytest.fixture(scope="function")
def model_endpoint(aws_session, image_uri, model_id, instance_type, startup_timeout):
    cleaned_id = clean_string(model_id.split("/")[1], "_./")
    endpoint_name = random_suffix_name(f"sglang-{cleaned_id}", 50)
    model_name = endpoint_name

    LOGGER.debug(f"Using image: {image_uri}")
    LOGGER.debug(f"Model ID: {model_id}")

    hf_token = get_hf_token(aws_session)
    role_arn = aws_session.resolve_role_arn(SAGEMAKER_ROLE)

    model = endpoint_config = endpoint = None
    try:
        LOGGER.info(f"Creating model: {model_name}")
        model = Model.create(
            model_name=model_name,
            primary_container=ContainerDefinition(
                image=image_uri,
                environment={
                    "SM_SGLANG_MODEL_PATH": model_id,
                    "HF_TOKEN": hf_token,
                },
            ),
            execution_role_arn=role_arn,
        )

        LOGGER.info(f"Creating endpoint config: {endpoint_name}")
        endpoint_config = EndpointConfig.create(
            endpoint_config_name=endpoint_name,
            production_variants=[
                ProductionVariant(
                    variant_name="AllTraffic",
                    model_name=model_name,
                    initial_instance_count=1,
                    instance_pools=build_instance_pools(instance_type),
                    capacity_reservation_config=ml_reservation_config(instance_type),
                    inference_ami_version=INFERENCE_AMI_VERSION,
                    container_startup_health_check_timeout_in_seconds=startup_timeout,
                ),
            ],
        )

        LOGGER.info(f"Deploying endpoint: {endpoint_name} (this may take 10-15 minutes)...")
        endpoint = Endpoint.create(
            endpoint_name=endpoint_name,
            endpoint_config_name=endpoint_name,
        )
        endpoint.wait_for_status("InService")
        LOGGER.info("Endpoint deployment completed successfully")
        log_capacity_placement(endpoint, endpoint_name)

        yield endpoint
    finally:
        _cleanup([endpoint, endpoint_config, model])
