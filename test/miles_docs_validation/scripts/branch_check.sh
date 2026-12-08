#!/bin/bash
# docs/miles/deployment/ec2.md, Using Your Own Miles Branch: mount checkouts over the
# bundled Miles, Megatron-LM and SGLang trees and check that the image imports them.
# The checkouts are the image's own commits plus a marker line.
set -euxo pipefail
: "${IMAGE:?}"
rm -rf ~/branch && mkdir -p ~/branch && cd ~/branch

git clone -q --depth 1 -b v0.2.0 https://github.com/radixark/miles.git miles
git init -q Megatron-LM
git -C Megatron-LM fetch -q --depth 1 https://github.com/radixark/Megatron-LM.git 809217f40d60ea671aa9958fcdbc754b33758e42
git -C Megatron-LM checkout -q FETCH_HEAD
git init -q sglang
git -C sglang fetch -q --depth 1 https://github.com/sgl-project/sglang.git fd017154ad278e753c47ee376de611561e2455ea
git -C sglang checkout -q FETCH_HEAD

echo 'DOCS_BRANCH_MARKER = "miles-branch"' >> miles/miles/__init__.py
echo 'DOCS_BRANCH_MARKER = "megatron-branch"' >> Megatron-LM/megatron/core/__init__.py
echo 'DOCS_BRANCH_MARKER = "sglang-branch"' >> sglang/python/sglang/__init__.py

MOUNTS="-v $(pwd)/miles:/root/miles -v $(pwd)/Megatron-LM:/root/Megatron-LM -v $(pwd)/sglang:/sgl-workspace/sglang"
docker run --rm --gpus all --ipc=host $MOUNTS $IMAGE python -c '
import megatron.core, miles, sglang
for module in (miles, megatron.core, sglang):
    print("BRANCH_IMPORT", module.__name__, module.__file__, module.DOCS_BRANCH_MARKER)
'
docker run --rm --gpus all --ipc=host $MOUNTS -w /root/miles $IMAGE python scripts/run_qwen3_dense.py --help
