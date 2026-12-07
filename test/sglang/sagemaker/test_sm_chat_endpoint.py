"""Integration test for serving endpoint with SGLang DLC — SageMaker SDK v3"""

import json
import logging
from pprint import pformat

import pytest

# To enable debugging, change logging.INFO to logging.DEBUG
LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO)


# TODO: when the image moves to SGLang v1.0.0 (sgl-project/sglang#47538), plain
# /invocations dispatches by body key. Add cases on this endpoint: a `prompt` body
# returns a completion, and a body with none of messages/prompt/input fails with
# ModelError (OriginalStatusCode 400).
@pytest.mark.parametrize(
    "instance_type",
    [["ml.g6.xlarge", "ml.g6.2xlarge", "ml.g6.4xlarge", "ml.g5.2xlarge", "ml.g5.12xlarge"]],
    indirect=True,
)
@pytest.mark.parametrize("model_id", ["Qwen/Qwen3-0.6B"], indirect=True)
def test_sglang_sagemaker_endpoint(model_endpoint, model_id):
    endpoint = model_endpoint

    prompt = "Write a python script to calculate square of n"
    payload = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2400,
            "temperature": 0.01,
            "top_p": 0.9,
            "top_k": 50,
        }
    )
    LOGGER.debug(f"Sending inference request with payload: {payload}")

    result = endpoint.invoke(body=payload, content_type="application/json")
    body = json.loads(result.body.read())
    LOGGER.info("Inference request invoked successfully")

    assert body, "Model response is empty, failing endpoint test!"

    LOGGER.info(f"Model response: {pformat(body)}")
    LOGGER.info("Inference test successful!")
