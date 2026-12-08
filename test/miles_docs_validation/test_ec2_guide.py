"""Temporary check of docs/miles/deployment/ec2.md on two EFA instances. Not for merge.

Runs the guide's commands as written on two instances from the CI capacity reservation:
one container per node, SSH between the containers, the all_reduce_perf EFA check, a Ray
cluster started by hand, the quick start's Qwen3-4B recipe across both nodes, and a branch
mounted over the bundled sources. Local /fsx directories stand in for the shared
filesystem, so the model is staged on both nodes.

Usage:
    TEST_IMAGE_URI=<ecr-image-uri> pytest test/miles_docs_validation/test_ec2_guide.py -v
"""

import concurrent.futures
import io
import logging
import os
import time

import pytest
from test_utils.efa_helpers import MASTER_CONTAINER_NAME, WORKER_CONTAINER_NAME, efa_instances

LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO)

IMAGE = os.environ["TEST_IMAGE_URI"]
INSTANCE_TYPE = os.environ.get("MULTI_NODE_INSTANCE_TYPE", "p4d.24xlarge")
HERE = os.path.dirname(os.path.abspath(__file__))
# Relative to the SSH home; SFTP does not expand ~.
STAGE_DIR = "miles_docs"
SCRIPTS = ("start_container.sh", "stage.sh", "branch_check.sh")

# The guide's SSH Between Nodes and Verify EFA commands, as the updated guide gives them.
SSHD = "docker exec miles bash -c 'ssh-keygen -A && /usr/sbin/sshd -p 2022'"
HEAD_KEY = (
    "docker exec miles bash -c 'mkdir -p -m 700 /root/.ssh && "
    'ssh-keygen -q -t ed25519 -N "" -f /root/.ssh/id_ed25519 && '
    "cp /root/.ssh/id_ed25519.pub /root/shared_data/head_key.pub'"
)
HEAD_SSH_CONFIG = (
    "docker exec miles bash -c "
    r"""'printf "Host *\n  Port 2022\n  StrictHostKeyChecking accept-new\n" > /root/.ssh/config'"""
)
AUTHORIZE = (
    "docker exec miles bash -c 'mkdir -p -m 700 /root/.ssh && "
    "cat /root/shared_data/head_key.pub >> /root/.ssh/authorized_keys'"
)
HOSTFILE = (
    "docker exec miles bash -c "
    r"""'printf "%s slots=8\n" {head_ip} {node_ip} > /root/shared_data/hosts.txt'"""
)
MPIRUN_BEFORE = (
    "docker exec miles mpirun -np 16 -N 8 -hostfile /root/shared_data/hosts.txt "
    "-x FI_PROVIDER=efa -x NCCL_DEBUG=INFO "
    "/usr/local/bin/all_reduce_perf -b 8 -e 1G -f 2 -g 1"
)
MPIRUN = (
    "docker exec miles miles-entrypoint mpirun -np 16 -N 8 --hostfile /root/shared_data/hosts.txt "
    "-x PATH -x LD_LIBRARY_PATH -x FI_PROVIDER=efa -x NCCL_DEBUG=INFO "
    "--mca pml '^cm' --mca btl tcp,self --mca btl_tcp_if_exclude lo,docker0 --bind-to none "
    "/usr/local/bin/all_reduce_perf -b 8 -e 1G -f 2 -g 1"
)
RAY_HEAD = (
    "docker exec miles miles-entrypoint ray start --head --node-ip-address {head_ip} "
    "--port 6379 --num-gpus 8 --disable-usage-stats"
)
RAY_WORKER = (
    "docker exec miles miles-entrypoint ray start --address {head_ip}:6379 "
    "--node-ip-address {node_ip} --num-gpus 8 --disable-usage-stats"
)
LAUNCH = (
    "docker exec -w /root/miles "
    "-e MILES_SCRIPT_EXTERNAL_RAY=1 -e MASTER_ADDR={head_ip} "
    "miles miles-entrypoint python scripts/run_qwen3_dense.py --model-name Qwen3-4B --num-nodes 2 "
    "--num-rollout 2 --no-enable-eval --no-save"
)
NCCL_IN_RAY_LOGS = (
    "docker exec miles bash -c \"grep -rhoE 'NET/OFI Selected provider is [a-z]+|via NET/[A-Za-z]+' "
    '/tmp/ray/session_latest/logs | sort | uniq -c"'
)
BRANCH_RUN = (
    "cd ~/branch && docker run --rm --gpus all "
    "--ipc=host --shm-size=32g --ulimit memlock=-1 --ulimit stack=67108864 --network=host "
    "-v /fsx/models:/root/models -v /fsx/datasets:/root/datasets -v /fsx/shared_data:/root/shared_data "
    "-v $(pwd)/miles:/root/miles -w /root/miles {image} "
    "python scripts/run_qwen3_dense.py --model-name Qwen3-4B --num-rollout 1 --no-enable-eval --no-save"
)


def run(conn, cmd, timeout=900, check=True, tail=200):
    """Run a command on a host and log the tail of its output."""
    result = conn.run(cmd, timeout=timeout, warn=True)
    for name, output in (("stdout", result.stdout), ("stderr", result.stderr)):
        lines = output.splitlines()
        LOGGER.info(
            f"{conn.host} {name}, last {min(tail, len(lines))} of {len(lines)} lines:\n"
            + "\n".join(lines[-tail:])
        )
    if check:
        assert result.ok, f"exit {result.return_code} on {conn.host}: {cmd}"
    return result


def output(result):
    return result.stdout + result.stderr


def summary(line):
    LOGGER.info(line)
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as f:
            f.write(f"- {line}\n")


def private_ip(conn):
    return conn.run(
        "TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token "
        '-H "X-aws-ec2-metadata-token-ttl-seconds: 60") && '
        'curl -s -H "X-aws-ec2-metadata-token: $TOKEN" '
        "http://169.254.169.254/latest/meta-data/local-ipv4",
        hide=True,
    ).stdout.strip()


@pytest.fixture(scope="module")
def nodes():
    """Two EFA instances, each running the guide's `miles` container."""
    with efa_instances(IMAGE, instance_type=INSTANCE_TYPE) as (head, worker, _):
        head_ip, node_ip = private_ip(head), private_ip(worker)
        for conn in (head, worker):
            # The harness's own containers hold the GPUs and port 2022.
            run(conn, f"docker rm -f {MASTER_CONTAINER_NAME} {WORKER_CONTAINER_NAME}", check=False)
            conn.run(f"mkdir -p ~/{STAGE_DIR}")
            for name in SCRIPTS:
                conn.put(os.path.join(HERE, "scripts", name), f"{STAGE_DIR}/{name}")
            run(conn, f"IMAGE={IMAGE} bash ~/{STAGE_DIR}/start_container.sh")
            run(conn, f"cp ~/{STAGE_DIR}/stage.sh /fsx/shared_data/stage.sh")
        gpus = head.run("nvidia-smi -L | wc -l", hide=True).stdout.strip()
        summary(f"2 x {INSTANCE_TYPE}, {gpus} GPUs each; image {IMAGE}")
        yield head, worker, head_ip, node_ip


def test_all_reduce_over_efa_between_containers(nodes):
    """SSH Between Nodes + Verify EFA: all_reduce_perf across both containers over EFA."""
    head, worker, head_ip, node_ip = nodes
    for conn in (head, worker):
        run(conn, SSHD)
    run(head, HEAD_KEY)
    # Shared-filesystem stand-in: give the worker the head's public key.
    public_key = head.run("cat /fsx/shared_data/head_key.pub", hide=True).stdout
    worker.put(io.BytesIO(public_key.encode()), "/fsx/shared_data/head_key.pub")
    for conn in (head, worker):
        run(conn, AUTHORIZE)
    run(head, HOSTFILE.format(head_ip=head_ip, node_ip=node_ip))

    # The command the guide gave before this change, with no SSH client config.
    before = run(head, MPIRUN_BEFORE, timeout=600, check=False)
    summary(f"previous guide's mpirun: exit {before.return_code}")

    run(head, HEAD_SSH_CONFIG)
    result = run(head, MPIRUN, timeout=1200)
    text = output(result)
    bandwidth = [line for line in text.splitlines() if "Avg bus bandwidth" in line]
    summary(f"updated guide's mpirun: exit 0, {' '.join(bandwidth).strip()}")
    assert "NET/OFI Selected provider is efa" in text, "NCCL did not select the EFA provider"
    assert "via NET/Socket" not in text, "NCCL fell back to TCP"
    assert "Out of bounds values : 0 OK" in text, "all_reduce_perf found wrong values"


def test_grpo_across_two_nodes(nodes):
    """Multi-Node Training: Ray started by hand, then the Qwen3-4B recipe on both nodes."""
    head, worker, head_ip, node_ip = nodes
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        staged = [
            pool.submit(
                run,
                conn,
                "docker exec miles miles-entrypoint bash /root/shared_data/stage.sh",
                3600,
            )
            for conn in (head, worker)
        ]
        for future in staged:
            future.result()

    run(head, RAY_HEAD.format(head_ip=head_ip))
    run(worker, RAY_WORKER.format(head_ip=head_ip, node_ip=node_ip))
    # The autoscaler's view lags a node joining by a few seconds.
    for _ in range(24):
        status = output(run(head, "docker exec miles ray status", tail=40))
        if "16.0 GPU" in status:
            break
        time.sleep(5)
    assert "16.0 GPU" in status, "the Ray cluster does not see 16 GPUs"

    result = run(head, LAUNCH.format(head_ip=head_ip), timeout=5400, tail=1500)
    text = output(result)
    rewards = [line for line in text.splitlines() if "rollout/raw_reward" in line]
    summary(f"two-node Qwen3-4B run: exit 0, {len(rewards)} lines with rollout/raw_reward")
    assert rewards, "no rollout metrics in the run's output"

    driver_efa = "NET/OFI Selected provider is efa" in text
    summary(f"NCCL EFA lines in the launcher's output: {driver_efa}")
    for conn in (head, worker):
        counts = output(run(conn, NCCL_IN_RAY_LOGS, check=False)).strip()
        summary(f"NCCL transports in {conn.host}'s Ray logs: {' / '.join(counts.splitlines())}")
        assert "via NET/Socket" not in counts, "NCCL fell back to TCP"
        assert "via NET/Libfabric" in counts, "no NCCL connection over EFA"

    for conn in (head, worker):
        run(conn, "docker exec miles ray stop --force", check=False)


def test_own_branch_mounted_over_the_bundled_sources(nodes):
    """Using Your Own Miles Branch: mounted checkouts are imported, and the recipe runs."""
    head, worker, _, _ = nodes
    for conn in (head, worker):
        run(conn, "docker rm -f miles", check=False)

    result = run(head, f"IMAGE={IMAGE} bash ~/{STAGE_DIR}/branch_check.sh", timeout=1800)
    imports = [line for line in output(result).splitlines() if line.startswith("BRANCH_IMPORT")]
    for line in imports:
        summary(line)
    assert any("/root/miles/miles/__init__.py miles-branch" in line for line in imports)
    assert any(
        "/root/Megatron-LM/megatron/core/__init__.py megatron-branch" in line for line in imports
    )
    assert any(
        "/sgl-workspace/sglang/python/sglang/__init__.py sglang-branch" in line for line in imports
    )

    result = run(head, BRANCH_RUN.format(image=IMAGE), timeout=3600, tail=600)
    rewards = [line for line in output(result).splitlines() if "rollout/raw_reward" in line]
    summary(f"quick start with the mounted Miles branch: exit 0, {len(rewards)} reward lines")
    assert rewards, "no rollout metrics in the run's output"
