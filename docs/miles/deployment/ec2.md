# EC2 Deployment

The Miles DLC is a training image. On one node, Miles' launcher scripts start a local Ray cluster and submit the job themselves. Across nodes, you
start the Ray cluster and point the launcher at it.

```bash
IMAGE=public.ecr.aws/deep-learning-containers/miles:0.2.0-gpu-py312-cu130-amzn2023-ec2
```

## Quick Start (single node)

This is upstream's [quick start](https://github.com/radixark/miles): GRPO on Qwen3-4B with 17k math problems, evaluated on AIME 2024. It needs a node
with 8 GPUs, such as a `p5.48xlarge`, and about 500 GB of free disk.

Start the container, with host directories for the models, datasets and checkpoints so they outlive it:

```bash
mkdir -p /data/models /data/datasets /data/shared_data
docker run --rm -it --gpus all \
  --ipc=host --shm-size=32g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --network=host \
  -v /data/models:/root/models \
  -v /data/datasets:/root/datasets \
  -v /data/shared_data:/root/shared_data \
  $IMAGE /bin/bash
```

The rest runs inside the container. Download the model and data:

```bash
hf download Qwen/Qwen3-4B --local-dir /root/models/Qwen3-4B
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/datasets/dapo-math-17k
hf download --repo-type dataset zhuzilin/aime-2024 --local-dir /root/datasets/aime-2024
```

Convert the model to Megatron's `torch_dist` format once. Keep the Hugging Face copy: the rollout engines read it.

```bash
cd /root/miles
MODEL_ARGS_LINE="$(python3 miles/utils/external_utils/model_args_utils.py qwen3-4B)" || exit 1
read -ra MODEL_ARGS <<< "${MODEL_ARGS_LINE}"
PYTHONPATH=/root/Megatron-LM python tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint /root/models/Qwen3-4B \
  --save /root/models/Qwen3-4B_torch_dist
```

Launch the run:

```bash
python scripts/run_qwen3_dense.py --model-name Qwen3-4B
```

The launcher starts a local Ray cluster and submits the job. Once the first rollout completes, the log prints a metrics line per rollout and per
training step; `rollout/raw_reward` is the number to watch. Checkpoints land in `/root/shared_data/checkpoints` every 20 rollouts, and relaunching the
same command resumes from the last one. On a `p5.48xlarge` a rollout of this recipe takes about 1.5 minutes. For a short check that everything works,
add `--num-rollout 3 --no-enable-eval --no-save`.

`--ipc=host`, which shares the host's `/dev/shm`, and the `memlock` limit are required: SGLang, Ray's object store and NCCL all share memory between
processes.

### Other models and GPU counts

The recipes under `/root/miles/scripts` follow the same flow; see Miles' [model guides](https://github.com/radixark/miles/tree/main/docs/models) for
each model's download and conversion. To run on part of a node, pass the GPU count and the GPUs to use:

```bash
python scripts/run_qwen3_dense.py --model-name Qwen3-4B --num-gpus-per-node 4 --cuda-visible-devices 0,1,2,3
```

Every launcher option is also an environment variable with the `MILES_SCRIPT_` prefix, for example `MILES_SCRIPT_MODEL_DIR` for `--model-dir`.

### Gated models and Weights & Biases

Pass `-e HF_TOKEN=<token>` to `docker run` for gated Hugging Face models, and `-e WANDB_API_KEY=<key>` to log runs to Weights & Biases.

## Multi-Node Training (EFA)

For multi-node training on EFA-capable instances (`p4d.24xlarge`, `p5.48xlarge`, `p5en.48xlarge`), the image ships EFA and the NCCL OFI plugin, so
collectives and weight updates between nodes flow over EFA. Put the instances in one cluster placement group, with a security group that allows all
traffic within itself, and mount the same shared filesystem (for example
[FSx for Lustre](https://docs.aws.amazon.com/fsx/latest/LustreGuide/what-is.html)) at the same path on every node for models, datasets and
checkpoints.

Start one container per node, with host networking and the node's EFA devices:

```bash
docker run -d --name miles --gpus all \
  --network host --ipc=host --shm-size=32g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  $(for d in /dev/infiniband/uverbs*; do echo --device "$d"; done) \
  -v /fsx/models:/root/models \
  -v /fsx/datasets:/root/datasets \
  -v /fsx/shared_data:/root/shared_data \
  $IMAGE sleep infinity
```

Start Ray on the head node, then join every other node to it, using each node's private IP. Run commands through `miles-entrypoint`, so the processes
Ray starts get the CUDA forward-compatibility setup on hosts with older drivers:

```bash
# head node
docker exec miles miles-entrypoint ray start --head --node-ip-address <head_private_ip> \
  --port 6379 --num-gpus 8 --disable-usage-stats

# every other node
docker exec miles miles-entrypoint ray start --address <head_private_ip>:6379 \
  --node-ip-address <node_private_ip> --num-gpus 8 --disable-usage-stats
```

Check that the cluster sees every GPU (`docker exec miles ray status`), then launch the recipe on the head node. `MILES_SCRIPT_EXTERNAL_RAY=1` tells
the launcher to use the running cluster instead of starting its own, and `MASTER_ADDR` makes Ray and `torch.distributed` bind to the head's interface.
`--num-nodes` sets how many nodes the trainer spans; the dense recipe below trains Qwen3-32B data-parallel across two nodes, and Miles'
[model guides](https://github.com/radixark/miles/tree/main/docs/models) give the node counts of the larger recipes:

```bash
docker exec -it -w /root/miles \
  -e MILES_SCRIPT_EXTERNAL_RAY=1 -e MASTER_ADDR=<head_private_ip> \
  miles miles-entrypoint python scripts/run_qwen3_dense.py --model-name Qwen3-32B --num-nodes 2
```

With an external cluster, Miles cannot add the Ray worker-port flags it uses on hosts whose ephemeral port range overlaps Ray's; see "Ports on each
node" in Miles' [launch script guide](https://github.com/radixark/miles/blob/main/docs/user-guide/launch-script.md) if a run fails with
`Address already in use`.

### Verify EFA

Run `all_reduce_perf` across the nodes before a long job. It is built against the image's EFA OpenMPI, so launch it with `mpirun` from the head
container (with SSH between the containers, see below), or check the transport in a training job's output:

```bash
docker exec miles mpirun -np 16 -N 8 -hostfile /root/shared_data/hosts.txt \
  -x FI_PROVIDER=efa -x NCCL_DEBUG=INFO \
  /usr/local/bin/all_reduce_perf -b 8 -e 1G -f 2 -g 1
```

`NET/OFI Selected provider is efa` confirms EFA is carrying the collectives; `NET/Socket` means NCCL fell back to TCP — check that the container got
the `/dev/infiniband` devices and runs with `--network host`. Miles' own runs log the same lines, since the image's `/etc/nccl.conf` sets
`NCCL_DEBUG=INFO`.

## SSH Between Nodes

The image ships an OpenSSH server for MPI launches but no host keys. Generate them and start the server on a spare port such as 2022 (`--network host`
leaves port 22 to the host), and add your public key to `/root/.ssh/authorized_keys`:

```bash
docker exec miles bash -c 'ssh-keygen -A && /usr/sbin/sshd -p 2022'
```

Restrict access to the cluster's security group and supply your own keys and hardening.

## Using Your Own Miles Branch

Mount your checkout over the bundled one; the packages are editable installs, so the mounted tree is imported as is:

```bash
docker run ... -v $(pwd)/miles:/root/miles $IMAGE /bin/bash
```

The same works for `/root/Megatron-LM` and `/sgl-workspace/sglang`. A branch whose dependencies differ from the release's can still fail to import.
