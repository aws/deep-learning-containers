#!/bin/bash
# docs/miles/deployment/ec2.md, Multi-Node Training: start one container per node.
# Local directories stand in for the shared filesystem the guide mounts at /fsx.
set -euxo pipefail
: "${IMAGE:?}"
sudo mkdir -p /fsx/models /fsx/datasets /fsx/shared_data
sudo chown -R "$(id -u):$(id -g)" /fsx

docker run -d --name miles --gpus all \
  --network host --ipc=host --shm-size=32g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  $(for d in /dev/infiniband/uverbs*; do echo --device "$d"; done) \
  -v /fsx/models:/root/models \
  -v /fsx/datasets:/root/datasets \
  -v /fsx/shared_data:/root/shared_data \
  $IMAGE sleep infinity
