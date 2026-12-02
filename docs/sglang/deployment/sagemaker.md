# Amazon SageMaker AI Deployment

Deploy SGLang on Amazon SageMaker AI endpoints. The SageMaker image variant accepts model configuration via environment variables and serves on port
8080\.

## Specifying the Model

The SageMaker image resolves the model in this order:

1. **`SM_SGLANG_MODEL_PATH` environment variable** — explicit Hugging Face ID or path
2. **`/opt/ml/model`** — when SageMaker mounts model artifacts via `ModelDataUrl` or `ModelDataSource`, the entrypoint uses this path by default

For gated models, also pass `HF_TOKEN`.

## SageMaker Python SDK v2

```python
from sagemaker.model import Model
from sagemaker.predictor import Predictor
from sagemaker.serializers import JSONSerializer

model = Model(
    image_uri="{{ images.latest_sglang_server_sagemaker }}",
    role="arn:aws:iam::<account_id>:role/<role_name>",
    predictor_cls=Predictor,
    env={"SM_SGLANG_MODEL_PATH": "openai/gpt-oss-20b"},
)

predictor = model.deploy(
    instance_type="ml.g5.2xlarge",
    initial_instance_count=1,
    inference_ami_version="al2023-ami-sagemaker-inference-gpu-4-1",
    serializer=JSONSerializer(),
)

response = predictor.predict({
    "model": "openai/gpt-oss-20b",
    "messages": [{"role": "user", "content": "What is deep learning?"}],
    "max_tokens": 256,
})
print(response)

# Cleanup
predictor.delete_model()
predictor.delete_endpoint(delete_endpoint_config=True)
```

## SageMaker Python SDK v3

```python
import json
import boto3
from sagemaker.core.resources import Endpoint, EndpointConfig, Model
from sagemaker.core.shapes import ContainerDefinition, ProductionVariant

model = Model.create(
    model_name="sglang-model",
    primary_container=ContainerDefinition(
        image="{{ images.latest_sglang_server_sagemaker }}",
        environment={"SM_SGLANG_MODEL_PATH": "openai/gpt-oss-20b"},
    ),
    execution_role_arn="arn:aws:iam::<account_id>:role/<role_name>",
)

ep_cfg = EndpointConfig.create(
    endpoint_config_name="sglang-config",
    production_variants=[
        ProductionVariant(
            variant_name="default",
            model_name="sglang-model",
            instance_type="ml.g5.2xlarge",
            initial_instance_count=1,
            inference_ami_version="al2023-ami-sagemaker-inference-gpu-4-1",
        ),
    ],
)

endpoint = Endpoint.create(endpoint_name="sglang-endpoint", endpoint_config_name="sglang-config")
endpoint.wait_for_status("InService")

smrt = boto3.client("sagemaker-runtime")
resp = smrt.invoke_endpoint(
    EndpointName="sglang-endpoint",
    ContentType="application/json",
    Body=json.dumps({
        "model": "openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": "What is deep learning?"}],
        "max_tokens": 256,
    }),
)
print(json.loads(resp["Body"].read()))

# Cleanup
endpoint.delete()
ep_cfg.delete()
model.delete()
```

## Boto3

```python
import json
import boto3

sm = boto3.client("sagemaker")
smrt = boto3.client("sagemaker-runtime")

sm.create_model(
    ModelName="sglang-model",
    PrimaryContainer={
        "Image": "{{ images.latest_sglang_server_sagemaker }}",
        "Environment": {"SM_SGLANG_MODEL_PATH": "openai/gpt-oss-20b"},
    },
    ExecutionRoleArn="arn:aws:iam::<account_id>:role/<role_name>",
)

sm.create_endpoint_config(
    EndpointConfigName="sglang-config",
    ProductionVariants=[{
        "VariantName": "default",
        "ModelName": "sglang-model",
        "InstanceType": "ml.g5.2xlarge",
        "InitialInstanceCount": 1,
        "InferenceAmiVersion": "al2023-ami-sagemaker-inference-gpu-4-1",
    }],
)

sm.create_endpoint(EndpointName="sglang-endpoint", EndpointConfigName="sglang-config")
sm.get_waiter("endpoint_in_service").wait(EndpointName="sglang-endpoint")

resp = smrt.invoke_endpoint(
    EndpointName="sglang-endpoint",
    ContentType="application/json",
    Body=json.dumps({
        "model": "openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": "What is deep learning?"}],
        "max_tokens": 256,
    }),
)
print(json.loads(resp["Body"].read()))

# Cleanup
sm.delete_endpoint(EndpointName="sglang-endpoint")
sm.delete_endpoint_config(EndpointConfigName="sglang-config")
sm.delete_model(ModelName="sglang-model")
```

## Routing `/invocations`

SageMaker sends every `InvokeEndpoint` request to `/invocations`, which SGLang serves as an OpenAI chat completion. The AL2023 SageMaker image
(`server-sagemaker-cuda`) can send it to another SGLang route instead. The first match wins:

1. **Per request:** `CustomAttributes="route=<path>"`, for example `route=/v1/embeddings`. This is the same contract as the DLC vLLM images.
2. **Per endpoint:** the `SAGEMAKER_INVOCATIONS_ROUTE` environment variable on the model, for example `/v1/rerank` for a reranker.
3. **Decision models:** `/v1/systemone` when the checkpoint is a decision model such as [Clef](#decision-models-clef), which SGLang serves on no other
   route.
4. Otherwise SGLang's chat completions.

```python
resp = smrt.invoke_endpoint(
    EndpointName="sglang-endpoint",
    ContentType="application/json",
    CustomAttributes="route=/v1/completions",
    Body=json.dumps({"model": "openai/gpt-oss-20b", "prompt": "Deep learning is", "max_tokens": 64}),
)
```

These routes can be reached: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/embeddings`, `/v1/rerank`, `/v1/score`,
`/v1/classify`, `/v1/decisions`, `/v1/systemone`, `/v1/audio/transcriptions`, `/v1/tokenize`, `/v1/detokenize`, `/generate`, `/encode`, `/classify`,
`/tokenize` and `/detokenize`. Any other route, including SGLang's admin routes (weight updates, LoRA loading, profiling, cache control), is refused
with HTTP 400, and an endpoint with any other `SAGEMAKER_INVOCATIONS_ROUTE` fails to start.

## Decision Models (Clef)

[Cloudflare/clef](https://huggingface.co/Cloudflare/clef) and [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash) answer typed
questions (`noul`, `choice` and `score`) with a probability for every allowed option, from one prefill and without generating text. SGLang serves them
on `/v1/systemone`, in the request and response shape of the System One API. On the AL2023 SageMaker image, `/invocations` goes there automatically,
so they need no routing settings. See the [SGLang decision models guide](https://docs.sglang.io/docs/supported-models/decision_models.md) for the
request fields.

Both checkpoints serve at tensor-parallel and pipeline-parallel size 1, so the BF16 weights must fit on one GPU. Clef Flash (9B, about 19 GB) fits one
L40S 48 GB (`ml.g6e.xlarge`), and is the variant tested on this image. Clef (27B, about 55 GB) needs one GPU with 80 GB or more (H100, H200, B200).

```python
import json
import boto3

sm = boto3.client("sagemaker")
smrt = boto3.client("sagemaker-runtime")

sm.create_model(
    ModelName="clef-flash",
    PrimaryContainer={
        "Image": "{{ images.latest_sglang_server_sagemaker }}",
        "Environment": {"SM_SGLANG_MODEL_PATH": "Cloudflare/clef-flash"},
    },
    ExecutionRoleArn="arn:aws:iam::<account_id>:role/<role_name>",
)
sm.create_endpoint_config(
    EndpointConfigName="clef-flash",
    ProductionVariants=[{
        "VariantName": "default",
        "ModelName": "clef-flash",
        "InstanceType": "ml.g6e.xlarge",
        "InitialInstanceCount": 1,
        "InferenceAmiVersion": "al2023-ami-sagemaker-inference-gpu-4-1",
        "ContainerStartupHealthCheckTimeoutInSeconds": 1200,
    }],
)
sm.create_endpoint(EndpointName="clef-flash", EndpointConfigName="clef-flash")
sm.get_waiter("endpoint_in_service").wait(EndpointName="clef-flash")

resp = smrt.invoke_endpoint(
    EndpointName="clef-flash",
    ContentType="application/json",
    Body=json.dumps({
        "model": "Cloudflare/clef-flash",
        "state": "The checkout API returns HTTP 503 for every request, so no customer can pay.",
        "questions": {
            "outage": {"type": "noul", "instructions": "Is a service unavailable?"},
            "team": {
                "type": "choice",
                "instructions": "Which team should handle this?",
                "criteria": {"payments": "Payments and checkout", "search": "Search and recommendations"},
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this?",
                "criteria": ["Not urgent", "Somewhat urgent", "Very urgent"],
            },
        },
    }),
)
answers = json.loads(resp["Body"].read())["answers"]
print(answers["outage"]["noul"], answers["team"]["choice"], answers["urgency"]["score"])
```

`noul` is the probability that the statement is true, `choice` is the most likely option, and `score` is the expected level index (0 for the first
level). Each `choice` and `score` answer also carries `confidence` and per-option `probabilities`.

## Model Artifacts

When `ModelDataUrl` (or `ModelDataSource`) points to a tarball/S3 prefix, SageMaker mounts the contents at `/opt/ml/model`. The entrypoint defaults
`--model-path` to that location, so `SM_SGLANG_MODEL_PATH` can be omitted:

```text
model.tar.gz
├── config.json              # standard model files (Hugging Face layout)
├── tokenizer.json
└── *.safetensors
```

## Notes

- GPU deployments require `inference_ami_version` — the default SageMaker host AMI has incompatible NVIDIA drivers for CUDA 13 images. See
  [ProductionVariant API reference](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ProductionVariant.html) for valid values.
- Any `SM_SGLANG_*` environment variable is converted to a `--<name>` SGLang server argument (e.g., `SM_SGLANG_CONTEXT_LENGTH=4096` →
  `--context-length 4096`).

For all configuration options including server arguments and SageMaker environment variables, see [Configuration](../configuration.md).
