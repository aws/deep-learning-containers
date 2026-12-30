import json
import os
import re
import time
from contextlib import ExitStack

import pytest
from sagemaker.core.resources import Endpoint, EndpointConfig, Model
from sagemaker.core.shapes import ContainerDefinition, ProductionVariant
from test_utils import random_suffix_name
from test_utils.constants import INFERENCE_AMI_VERSION_CU13, SAGEMAKER_ROLE
from test_utils.instance_capacity import build_instance_pools, ml_reservation_config

DEVICE_TYPE = os.getenv("SM_DEVICE_TYPE")
GPU_INSTANCES = ["ml.g6.xlarge", "ml.g6.2xlarge", "ml.g6.4xlarge"]
CHAT = {
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "temperature": 0,
    "max_tokens": 16,
}


@pytest.fixture(scope="module")
def endpoint_name(aws_session, image_uri):
    assert DEVICE_TYPE in ("cpu", "gpu"), "Set SM_DEVICE_TYPE from the image config"
    name = random_suffix_name(f"hf-llamacpp-{DEVICE_TYPE}", 50)
    gpu = DEVICE_TYPE == "gpu"
    variant = ProductionVariant(
        variant_name="AllTraffic",
        model_name=name,
        initial_instance_count=1,
        container_startup_health_check_timeout_in_seconds=600,
        instance_type=None if gpu else "ml.c6i.2xlarge",
        instance_pools=build_instance_pools(GPU_INSTANCES) if gpu else None,
        capacity_reservation_config=ml_reservation_config(GPU_INSTANCES) if gpu else None,
        variant_instance_provision_timeout_in_seconds=600 if gpu else None,
        inference_ami_version=INFERENCE_AMI_VERSION_CU13 if gpu else None,
    )

    with ExitStack() as cleanup:
        model = Model.create(
            model_name=name,
            execution_role_arn=aws_session.resolve_role_arn(SAGEMAKER_ROLE),
            primary_container=ContainerDefinition(
                image=image_uri,
                environment={
                    "HF_MODEL_ID": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
                    "LLAMA_ARG_HF_FILE": "qwen2.5-0.5b-instruct-q4_0.gguf",
                    "LLAMA_ARG_CTX_SIZE": "4096",
                    "LLAMA_ARG_LOG_VERBOSITY": "4" if gpu else "3",
                },
            ),
        )
        cleanup.callback(model.delete)
        config = EndpointConfig.create(endpoint_config_name=name, production_variants=[variant])
        cleanup.callback(config.delete)
        endpoint = Endpoint.create(endpoint_name=name, endpoint_config_name=name)
        cleanup.callback(endpoint.delete)
        endpoint.wait_for_status("InService", timeout=1800)
        yield name


@pytest.fixture(scope="module")
def runtime(aws_session):
    return aws_session.session.client("sagemaker-runtime")


def test_chat(runtime, endpoint_name):
    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name, ContentType="application/json", Body=json.dumps(CHAT)
    )
    body = json.loads(response["Body"].read())
    assert body["model"] == "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
    message = body["choices"][0]["message"]
    assert message["role"] == "assistant"
    assert message["content"].strip()


def test_tokenize_route(runtime, endpoint_name):
    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        CustomAttributes="route=/tokenize",
        Body=json.dumps({"content": "Hello, SageMaker!"}),
    )
    tokens = json.loads(response["Body"].read())["tokens"]
    assert tokens and all(isinstance(token, int) and token >= 0 for token in tokens)


def test_streaming_chat(runtime, endpoint_name):
    response = runtime.invoke_endpoint_with_response_stream(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="text/event-stream",
        Body=json.dumps({**CHAT, "stream": True}),
    )
    assert response["ContentType"].split(";")[0] == "text/event-stream"
    stream = bytearray()
    for event in response["Body"]:
        assert "PayloadPart" in event, event
        stream.extend(event["PayloadPart"]["Bytes"])
    data = [line[5:].strip() for line in stream.decode().splitlines() if line.startswith("data:")]
    assert data and data[-1] == "[DONE]"
    content = "".join(
        choice["delta"].get("content") or ""
        for chunk in data[:-1]
        for choice in json.loads(chunk)["choices"]
    )
    assert content.strip()


@pytest.mark.skipif(DEVICE_TYPE != "gpu", reason="CUDA only")
def test_cuda_offload(aws_session, endpoint_name):
    logs = aws_session.session.client("logs")
    group = f"/aws/sagemaker/Endpoints/{endpoint_name}"
    paginator = logs.get_paginator("filter_log_events")
    deadline = time.monotonic() + 300
    offloaded = cuda_buffer = False
    while time.monotonic() < deadline:
        try:
            for page in paginator.paginate(logGroupName=group):
                for event in page["events"]:
                    line = event["message"]
                    if re.search(r"offloaded [1-9]\d*/\d+ layers to GPU", line):
                        offloaded = True
                    if re.search(r"CUDA\d+ model buffer size =\s*[1-9]", line):
                        cuda_buffer = True
                    if offloaded and cuda_buffer:
                        return
        except logs.exceptions.ResourceNotFoundException:
            pass
        time.sleep(15)
    pytest.fail(f"Missing CUDA offload evidence in {group}: {offloaded=}, {cuda_buffer=}")
