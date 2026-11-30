"""Hugging Face inference on Trainium2 with the native Torch NeuronX backend.

Each case runs in eager mode and with `torch.compile(backend="neuron")`:
- transformers_neuron_inference.py checks Transformers (encoder, decoder and
  generation), Sentence Transformers, a Diffusers UNet and a tiny Stable
  Diffusion pipeline (end to end) against CPU.
- hf_serve_neuron_inference.py serves models through the image entrypoint
  (hf-serve) with zero-code tasks (text-classification, text-to-image) and a
  custom handler.
"""

import os

import boto3
import pytest

from packaging.version import Version

from test import test_utils
from test.test_utils import ec2


def _instance_types_available_in_region(instance_types):
    """Drop instance types the current region does not offer, so the tests skip
    (empty parameter set) instead of failing at RunInstances where Trainium2 is
    not available (e.g. the release/RC pipeline region)."""
    if not instance_types:
        return instance_types
    region = (
        os.getenv("AWS_REGION")
        or os.getenv("AWS_DEFAULT_REGION")
        or boto3.Session().region_name
        or "us-west-2"
    )
    try:
        client = boto3.client("ec2", region_name=region)
        response = client.describe_instance_type_offerings(
            LocationType="region",
            Filters=[{"Name": "instance-type", "Values": list(instance_types)}],
        )
        offered = {o["InstanceType"] for o in response["InstanceTypeOfferings"]}
    except Exception:
        # Availability unknown (e.g. no creds at collection) -> keep current behavior.
        return instance_types
    return [it for it in instance_types if it in offered]


NEURON_INSTANCE_TYPES = _instance_types_available_in_region(
    ec2.get_ec2_instance_type(
        default="trn2.3xlarge", processor="neuronx", job_type="inference"
    )
)


@pytest.fixture(autouse=True)
def native_huggingface_image(pytorch_inference_neuronx):
    _, version = test_utils.get_framework_and_version_from_tag(pytorch_inference_neuronx)
    if Version(version) < Version("2.13"):
        pytest.skip("Native Torch NeuronX inference requires a PyTorch 2.13+ image")


def _run_in_container(ec2_connection, image, region, script, mode):
    # The container supplies userspace Neuron libraries; the host needs a current driver.
    ec2_connection.run(
        "sudo apt-get update && sudo apt-get install -y aws-neuronx-dkms", timeout=600
    )
    container_name = f"hf_neuron_inference_{script.split('_')[0]}_{mode}"
    ec2.execute_ec2_training_test(
        ec2_connection,
        image,
        f"python3 /test/bin/huggingface/{script} --mode {mode}",
        region=region,
        large_shm=True,
        container_name=container_name,
        timeout=3600,
        bin_bash_entrypoint=True,
    )


@pytest.mark.usefixtures("huggingface_only")
@pytest.mark.processor("neuronx")
@pytest.mark.neuronx_test
@pytest.mark.team("neuron")
@pytest.mark.model("tiny-bert-qwen3-stable-diffusion")
@pytest.mark.integration("huggingface_neuron_inference")
@pytest.mark.parametrize("ec2_instance_ami", [test_utils.UL22_BASE_NEURON_US_WEST_2], indirect=True)
@pytest.mark.parametrize("ec2_instance_type", NEURON_INSTANCE_TYPES, indirect=True)
@pytest.mark.parametrize("mode", ["eager", "compiled"])
def test_huggingface_neuron_inference(pytorch_inference_neuronx, ec2_connection, region, mode):
    _run_in_container(
        ec2_connection,
        pytorch_inference_neuronx,
        region,
        "transformers_neuron_inference.py",
        mode,
    )


@pytest.mark.usefixtures("huggingface_only")
@pytest.mark.processor("neuronx")
@pytest.mark.neuronx_test
@pytest.mark.team("neuron")
@pytest.mark.model("tiny-bert-stable-diffusion")
@pytest.mark.integration("huggingface_neuron_hf_serve")
@pytest.mark.parametrize("ec2_instance_ami", [test_utils.UL22_BASE_NEURON_US_WEST_2], indirect=True)
@pytest.mark.parametrize("ec2_instance_type", NEURON_INSTANCE_TYPES, indirect=True)
@pytest.mark.parametrize("mode", ["eager", "compiled"])
def test_huggingface_neuron_hf_serve(pytorch_inference_neuronx, ec2_connection, region, mode):
    _run_in_container(
        ec2_connection,
        pytorch_inference_neuronx,
        region,
        "hf_serve_neuron_inference.py",
        mode,
    )
