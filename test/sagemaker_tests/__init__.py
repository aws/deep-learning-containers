# Copyright 2018-2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.
from __future__ import absolute_import

import logging
import re
import time

from contextlib import contextmanager
from datetime import datetime, timezone

import boto3
import botocore.exceptions
import sagemaker

from botocore.config import Config
from sagemaker.instance_group import InstanceGroup
from tenacity import retry, retry_if_exception_type, wait_fixed, stop_after_delay

from test.test_utils.ecr import reupload_image_to_test_ecr

LOGGER = logging.getLogger(__name__)

# A training job that can't get capacity can sit in the "Pending" secondary status for hours instead
# of failing with CapacityError. Its instances still count against the account quota, so other jobs
# fail with ResourceLimitExceeded. While another instance type is left to try in the region, give up
# on the job after this long. Jobs that do get capacity can take over 10 minutes (seen on p4d), so a
# job with nothing else to try keeps waiting until the test timeout stops it.
TRAINING_JOB_PENDING_TIMEOUT_MINUTES = 10

# Instance types with at least as many GPUs to try, in order, when a training job can't get capacity
# or quota for the requested instance type. 4-GPU G instances rarely had training capacity in
# us-west-2, so ml.p4d.24xlarge (8 GPUs, usually available within minutes) is the last resort.
TRAINING_INSTANCE_TYPE_FALLBACKS = {
    "ml.g6.xlarge": ["ml.g6e.xlarge", "ml.g5.xlarge", "ml.g4dn.xlarge"],
    "ml.g6.12xlarge": ["ml.g6e.12xlarge", "ml.g5.12xlarge", "ml.g4dn.12xlarge", "ml.p4d.24xlarge"],
}

# It is possible to have such low capacity on certain instance types that the test is never able to
# run due to ICE errors. In these cases, we are forced to xfail/skip the test, or end up causing
# pipelines to fail forever. We have approval to skip the test when this type of ICE error occurs
# for p4de. Will need approval for each new instance type to be added to this list.
LOW_AVAILABILITY_INSTANCE_TYPES = ["ml.p4de.24xlarge"]

NO_P4_REGIONS = [
    "af-south-1",
    "ap-east-1",
    "ap-northeast-3",
    "ap-southeast-1",
    "ap-southeast-2",
    "ap-south-1",
    "ca-central-1",
    "eu-central-1",
    "eu-north-1",
    "eu-west-2",
    "eu-west-3",
    "eu-south-1",
    "me-south-1",
    "sa-east-1",
    "us-west-1",
    "cn-northwest-1",
    "il-central-1",
]

NO_G5_REGIONS = [
    "us-west-1",
    "ca-west-1",
    "mx-cental-1",
    "af-south-1",
    "ap-east-1",
    "ap-south-2",
    "ap-southeast-5",
    "ap-southeast-4",
    "ap-northeast-3",
    "ap-southeast-1",
    "ap-southeast-7",
    "eu-south-1",
    "eu-west-3",
    "eu-south-2",
    "eu-central-2",
    "me-south-1",
]

P5_AVAIL_REGIONS = [
    "us-east-1",
    "us-west-2",
]


class SMInstanceCapacityError(Exception):
    pass


class SMResourceLimitExceededError(Exception):
    pass


class SMThrottlingError(Exception):
    pass


class TrainingJobCleanupSession(sagemaker.Session):
    """
    sagemaker.Session that cleans up after a training job it is waiting on:
    - If pending_timeout_minutes is set and the job is still waiting for capacity after that long,
      stop it and raise CapacityError, so callers move on like for a job that failed with it.
    - If waiting is interrupted, e.g. by a test timeout, stop the job, so it doesn't keep holding
      quota and run after the test has already failed.
    """

    pending_timeout_minutes = None

    def wait_for_job(self, job, *args, **kwargs):
        with self._stop_job_on_error(job):
            self._wait_while_pending(job)
            return super().wait_for_job(job, *args, **kwargs)

    def logs_for_job(self, job_name, wait=False, *args, **kwargs):
        if not wait:
            return super().logs_for_job(job_name, wait, *args, **kwargs)
        with self._stop_job_on_error(job_name):
            self._wait_while_pending(job_name)
            return super().logs_for_job(job_name, wait, *args, **kwargs)

    @contextmanager
    def _stop_job_on_error(self, job_name):
        try:
            yield
        except BaseException:
            self._stop_job_if_in_progress(job_name)
            raise

    def _wait_while_pending(self, job_name, poll=30):
        if not self.pending_timeout_minutes:
            return
        while True:
            desc = self.sagemaker_client.describe_training_job(TrainingJobName=job_name)
            status = desc.get("SecondaryStatus")
            if status not in ("Starting", "Pending"):
                return
            pending = [
                transition
                for transition in desc.get("SecondaryStatusTransitions", [])
                if transition["Status"] == "Pending"
            ]
            # Only a job that is waiting for capacity right now counts. One that got capacity can
            # go back to Starting, and must not be stopped for its earlier time in Pending.
            if status == "Pending" and pending:
                pending_time = datetime.now(timezone.utc) - pending[-1]["StartTime"]
                if pending_time.total_seconds() > self.pending_timeout_minutes * 60:
                    raise sagemaker.exceptions.CapacityError(
                        message=(
                            f"CapacityError: training job {job_name} was still waiting for "
                            f"capacity after {self.pending_timeout_minutes} minutes"
                        ),
                        allowed_statuses=["Completed"],
                        actual_status=desc["TrainingJobStatus"],
                    )
            time.sleep(poll)

    def _stop_job_if_in_progress(self, job_name):
        try:
            desc = self.sagemaker_client.describe_training_job(TrainingJobName=job_name)
            if desc["TrainingJobStatus"] == "InProgress":
                LOGGER.warning(f"Stopping training job {job_name}")
                self.sagemaker_client.stop_training_job(TrainingJobName=job_name)
        except botocore.exceptions.ClientError as e:
            LOGGER.warning(f"Failed to stop training job {job_name}: {e}")


def get_sagemaker_session(region, default_bucket=None):
    return TrainingJobCleanupSession(
        boto_session=boto3.Session(region_name=region), default_bucket=default_bucket
    )


def get_instance_type_fallbacks(job_args):
    """
    Return job_args, followed by a copy of it for each fallback in TRAINING_INSTANCE_TYPE_FALLBACKS.
    The instance type comes from "instance_type", or from "instance_groups" when all groups use the
    same one.

    :param job_args: dict of training job arguments, e.g. estimator parameters
    :return: list of dicts
    """
    instance_groups = job_args.get("instance_groups")
    if instance_groups:
        group_instance_types = {group.instance_type for group in instance_groups}
        if len(group_instance_types) != 1:
            return [job_args]
        return [job_args] + [
            {
                **job_args,
                "instance_groups": [
                    InstanceGroup(group.instance_group_name, fallback, group.instance_count)
                    for group in instance_groups
                ],
            }
            for fallback in TRAINING_INSTANCE_TYPE_FALLBACKS.get(group_instance_types.pop(), [])
        ]
    return [job_args] + [
        {**job_args, "instance_type": fallback}
        for fallback in TRAINING_INSTANCE_TYPE_FALLBACKS.get(job_args.get("instance_type"), [])
    ]


def get_sagemaker_client(region):
    return boto3.Session(region_name=region).client(
        "sagemaker", config=Config(retries={"max_attempts": 10})
    )


def get_sagemaker_runtime_client(region):
    return boto3.Session(region_name=region).client(
        "runtime.sagemaker", config=Config(retries={"max_attempts": 10})
    )


def get_unique_name_from_tag(image_uri):
    """
    Return the unique from the image tag.

    :param image_uri: ECR image URI
    :return: unique name
    """
    return re.sub("[^A-Za-z0-9]+", "", image_uri)


def get_account_id_from_image_uri(image_uri):
    """
    Find the account ID where the image is located

    :param image_uri: <str> ECR image URI
    :return: <str> AWS Account ID
    """
    return image_uri.split(".")[0]


def get_ecr_image_region(ecr_image):
    ecr_registry, _ = ecr_image.split("/")
    region_search = re.search(
        r"(us(-gov)?|af|ap|ca|cn|eu|il|me|sa)-(central|(north|south)?(east|west)?)-\d+",
        ecr_registry,
    )
    return region_search.group()


def get_ecr_image(ecr_image, region):
    """
    It uploads image to the aws region and return image uri
    """
    image_repo_uri, image_tag = ecr_image.split(":")
    _, image_repo_name = image_repo_uri.split("/")
    target_image_repo_name = f"{image_repo_name}"
    regional_ecr_image = reupload_image_to_test_ecr(ecr_image, target_image_repo_name, region)
    return regional_ecr_image


@retry(
    reraise=True,
    retry=retry_if_exception_type(
        (SMInstanceCapacityError, SMResourceLimitExceededError, SMThrottlingError)
    ),
    stop=stop_after_delay(20 * 60),
    wait=wait_fixed(60),
)
def invoke_sm_helper_function(ecr_image, sagemaker_regions, test_function, *test_function_args):
    """
    Used to invoke SM job defined in the helper functions in respective test file. The ECR image and
    the sagemaker session are passed explicitly depending on the AWS region.
    This function will rerun for all SM regions after a defined wait time if capacity issues occur.

    E.g
    invoke_sm_helper_function(ecr_image, sagemaker_regions, test_function_to_be_executed,
                                test_function_arg1, test_function_arg2, test_function_arg3)

    That way {@param test_function_to_be_executed} will be sequentially executed in
    {@param sagemaker_regions} with all provided test_function_args

    :param ecr_image: ECR image in us-west-2 region
    :param sagemaker_regions: List of SageMaker regions
    :param test_function: Function to invoke
    :param test_function_args: Helper function args

    :return: None
    """

    ecr_image_region = get_ecr_image_region(ecr_image)
    error = None
    for region in sagemaker_regions:
        sagemaker_session = get_sagemaker_session(region)
        # Reupload the image to test region if needed
        tested_ecr_image = (
            get_ecr_image(ecr_image, region) if region != ecr_image_region else ecr_image
        )
        # Skip tests if region is ap-northeast-2
        if region == "ap-northeast-2" and "tensorflow" in ecr_image:
            return
        try:
            test_function(tested_ecr_image, sagemaker_session, *test_function_args)
            return
        except sagemaker.exceptions.UnexpectedStatusException as e:
            if "CapacityError" in str(e):
                error = e
                continue
            else:
                raise e
        except botocore.exceptions.ClientError as e:
            if any(
                exception_type in str(e)
                for exception_type in ["ThrottlingException", "ResourceLimitExceeded"]
            ):
                error = e
                continue
            else:
                raise e
    if "CapacityError" in str(error):
        raise SMInstanceCapacityError from error
    elif "ResourceLimitExceeded" in str(error):
        raise SMResourceLimitExceededError from error
    else:
        raise SMThrottlingError from error


def _endpoint_instance_types(ecr_image, instance_type):
    """Return the instance types to try, in order, when the requested one has no capacity."""
    if "huggingface-pytorch-inference" in ecr_image and str(instance_type).startswith("ml.g5."):
        # These tests need one GPU. g4dn (T4) is an older, more available pool with more quota.
        return [instance_type, "ml.g4dn.4xlarge"]
    return [instance_type]


def _stop_endpoint_retry(retry_state):
    """Give up after 20 minutes, or after 4 hours for tests with a fallback instance type.

    Single-GPU capacity frees up over hours, and only the tests that failed are retried.
    """
    instance_types = _endpoint_instance_types(
        retry_state.kwargs.get("ecr_image", ""), retry_state.kwargs.get("instance_type")
    )
    limit_minutes = 4 * 60 if len(instance_types) > 1 else 20
    return retry_state.seconds_since_start > limit_minutes * 60


@retry(
    reraise=True,
    retry=retry_if_exception_type(
        (SMInstanceCapacityError, SMResourceLimitExceededError, SMThrottlingError)
    ),
    stop=_stop_endpoint_retry,
    wait=wait_fixed(60),
)
def invoke_sm_endpoint_helper_function(
    ecr_image,
    sagemaker_regions,
    test_function,
    local_model_paths=None,
    model_helper=None,
    mme_folder_name=None,
    dump_logs_from_cloudwatch=None,
    **test_function_args,
):
    ecr_image_region = get_ecr_image_region(ecr_image)
    error = None
    requested_instance_type = test_function_args.get("instance_type")
    attempts = [
        (instance_type, region)
        for instance_type in _endpoint_instance_types(ecr_image, requested_instance_type)
        for region in sagemaker_regions
    ]
    for instance_type, region in attempts:
        if instance_type != requested_instance_type:
            LOGGER.info(
                f"No capacity for {requested_instance_type}, trying {instance_type} in {region}"
            )
            test_function_args["instance_type"] = instance_type
        sagemaker_client = get_sagemaker_client(region)
        boto_session = boto3.Session(region_name=region)
        sagemaker_runtime_client = get_sagemaker_runtime_client(region)
        sagemaker_session = sagemaker.Session(boto_session=boto3.Session(region_name=region))
        # Reupload the image to test region if needed
        tested_ecr_image = (
            get_ecr_image(ecr_image, region) if region != ecr_image_region else ecr_image
        )

        # Run model setup if needed
        tested_model_data = None
        if model_helper and local_model_paths:
            if not mme_folder_name:
                tested_model_data = model_helper(
                    region=region, boto_session=boto_session, local_path=local_model_paths[0]
                )
            else:
                tested_model_data = model_helper(
                    region=region,
                    boto_session=boto_session,
                    mme_folder_name=mme_folder_name,
                    path_list=local_model_paths,
                )

        # Run test function
        try:
            return_value = test_function(
                image_uri=tested_ecr_image,
                boto_session=boto_session,
                sagemaker_client=sagemaker_client,
                sagemaker_runtime_client=sagemaker_runtime_client,
                sagemaker_session=sagemaker_session,
                model_data=tested_model_data,
                region=region,
                **test_function_args,
            )
            return return_value
        except sagemaker.exceptions.UnexpectedStatusException as e:
            if "CapacityError" in str(e):
                error = e
                continue
            else:
                if dump_logs_from_cloudwatch:
                    dump_logs_from_cloudwatch(e, region)
                raise e
        except botocore.exceptions.ClientError as e:
            if any(
                exception_type in str(e)
                for exception_type in ["ThrottlingException", "ResourceLimitExceeded"]
            ):
                error = e
                continue
            else:
                if dump_logs_from_cloudwatch:
                    dump_logs_from_cloudwatch(e, region)
                raise e
        except Exception as e:
            if dump_logs_from_cloudwatch:
                dump_logs_from_cloudwatch(e, region)
            raise
    if "CapacityError" in str(error):
        raise SMInstanceCapacityError from error
    elif "ResourceLimitExceeded" in str(error):
        raise SMResourceLimitExceededError from error
    else:
        raise SMThrottlingError from error
