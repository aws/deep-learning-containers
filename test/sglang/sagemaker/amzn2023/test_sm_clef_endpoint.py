"""SageMaker endpoint test for a decision model (Clef) on the SGLang AL2023 image.

Clef answers typed questions from one prefill and generates no text, and SGLang serves
it on /v1/systemone only. SageMaker sends every request to /invocations, so this checks
the image's /invocations routing end to end: a plain InvokeEndpoint call, an explicit
CustomAttributes route, and refusal of SGLang's admin routes.
"""

import json
import logging
from pprint import pformat

import pytest
from botocore.exceptions import ClientError

LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO)

# Cloudflare/clef-flash at Hub revision 22b75507981345858dd152fbd9a6f8c0c4068b0a,
# packed flat (tar czf clef-flash.tar.gz -C <snapshot> .) so CI skips the Hub.
CLEF_FLASH_S3_URI = "s3://dlc-cicd-models/llm-models/clef-flash.tar.gz"

CLEF_REQUEST = {
    "state": "The checkout API returns HTTP 503 for every request, so no customer can pay.",
    "questions": {
        "outage": {"type": "noul", "instructions": "Is a service unavailable?"},
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {
                "payments": "Payments and checkout",
                "search": "Search and recommendations",
            },
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this?",
            "criteria": ["Not urgent", "Somewhat urgent", "Very urgent"],
        },
    },
}


def _invoke(runtime, endpoint_name, payload, custom_attributes=None):
    kwargs = {
        "EndpointName": endpoint_name,
        "ContentType": "application/json",
        "Body": json.dumps(payload),
    }
    if custom_attributes is not None:
        kwargs["CustomAttributes"] = custom_attributes
    return json.loads(runtime.invoke_endpoint(**kwargs)["Body"].read())


def _assert_clef_decisions(body):
    LOGGER.info(f"Clef response: {pformat(body)}")
    answers = body["answers"]
    assert set(answers) == set(CLEF_REQUEST["questions"])
    assert answers["outage"]["noul"] > 0.5, "a checkout API failing every request is an outage"
    assert answers["team"]["choice"] == "payments"
    assert sum(answers["team"]["probabilities"].values()) == pytest.approx(1, abs=1e-2)
    # The score is the expected level index: 0 to len(levels) - 1.
    levels = CLEF_REQUEST["questions"]["urgency"]["criteria"]
    assert 0 <= answers["urgency"]["score"] <= len(levels) - 1
    assert body["usage"]["output_tokens"] == 0, "Clef decides without generating"


@pytest.mark.parametrize(
    "instance_type",
    # One L40S 48GB at every rung; Clef checkpoints serve only at TP 1.
    [["ml.g6e.xlarge", "ml.g6e.2xlarge", "ml.g6e.4xlarge", "ml.g6e.8xlarge"]],
    indirect=True,
)
@pytest.mark.parametrize("model_id", ["Cloudflare/clef-flash"], indirect=True)
@pytest.mark.parametrize("model_s3_uri", [CLEF_FLASH_S3_URI], indirect=True)
@pytest.mark.parametrize("startup_timeout", [1200], indirect=True)
def test_clef_decisions_through_invocations(model_endpoint, model_id, aws_session):
    runtime = aws_session.session.client("sagemaker-runtime")
    endpoint_name = model_endpoint.endpoint_name
    payload = {"model": model_id, **CLEF_REQUEST}

    # From SGLang v1.0.0 (sgl-project/sglang#47538) this also checks that the decision
    # default runs before SGLang's own body-key dispatch, which answers a System One
    # body with 400.
    LOGGER.info("Plain InvokeEndpoint: a decision checkpoint defaults to /v1/systemone")
    _assert_clef_decisions(_invoke(runtime, endpoint_name, payload))

    LOGGER.info("CustomAttributes route=/v1/systemone")
    _assert_clef_decisions(
        _invoke(runtime, endpoint_name, payload, custom_attributes="route=/v1/systemone")
    )

    LOGGER.info("SGLang admin routes stay unreachable through /invocations")
    with pytest.raises(ClientError) as error:
        _invoke(runtime, endpoint_name, {}, custom_attributes="route=/flush_cache")
    assert error.value.response["Error"]["Code"] == "ModelError"
    assert error.value.response["OriginalStatusCode"] == 400
