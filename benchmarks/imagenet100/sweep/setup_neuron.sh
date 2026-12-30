#!/bin/bash
# Prepare a Trainium machine (Neuron deep learning AMI): environment, code, images.
# Usage: bash setup_neuron.sh /data   (a folder with at least 60 GB free)
# NEFF_CACHE=s3://BUCKET/neff_cache.tgz restores programs compiled on another machine.
set -euo pipefail
ROOT=${1:?folder for the environment and the data}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
BASE=$(ls -d /opt/aws_neuronx_venv_torch_neuronx_* | sort -V | tail -1)
REVISION=0519dc2f402a3a18c6e57f7913db059215eee25b # clane9/imagenet-100
URL=https://huggingface.co/datasets/clane9/imagenet-100/resolve/$REVISION/data

mkdir -p "$ROOT/parquet"
if [ ! -x "$ROOT/venv/bin/python" ]; then
    "$BASE/bin/python" -m venv "$ROOT/venv"
    # See the packages of the AMI's environment. torch-neuronx is an editable
    # install there, so its own .pth files have to run too: addsitedir does that.
    SITE=$("$BASE/bin/python" -c "import site; print(site.getsitepackages()[0])")
    echo "import site; site.addsitedir('$SITE')" >"$("$ROOT/venv/bin/python" -c "import site; print(site.getsitepackages()[0])")/ami.pth"
fi
TORCH=$("$ROOT/venv/bin/python" -c "import torch; print(torch.__version__.split('+')[0])")
"$ROOT/venv/bin/pip" install -q -e "$REPO" "torch==$TORCH" pyarrow
# PyPI serves the CUDA build of torchvision, which does not load beside a CPU torch
"$ROOT/venv/bin/pip" install -q --no-deps --force-reinstall torchvision \
    --index-url https://download.pytorch.org/whl/cpu
"$ROOT/venv/bin/python" - <<PY
import torch, torch_neuronx, torchvision
assert torch.__version__.startswith("$TORCH"), torch.__version__
print("torch", torch.__version__, "torch_neuronx", torch_neuronx.__version__)
PY

if [ ! -f "$ROOT/in100/validation.npz" ]; then
    { for i in $(seq -f '%05g' 0 16); do echo "train-$i-of-00017.parquet"; done
      echo validation-00000-of-00001.parquet; } |
        xargs -P 6 -I{} sh -c "[ -f '$ROOT/parquet/{}' ] || {
            curl -sfL --retry 5 -C - -o '$ROOT/parquet/{}.part' '$URL/{}' &&
            mv '$ROOT/parquet/{}.part' '$ROOT/parquet/{}'; }"
    "$ROOT/venv/bin/python" "$HERE/data.py" --parquet "$ROOT/parquet" \
        --out "$ROOT/in100" --workers "$(nproc)"
fi
if [ -n "${NEFF_CACHE:-}" ] && [ ! -d /tmp/neff_cache ]; then
    aws s3 cp --only-show-errors "$NEFF_CACHE" "$ROOT/neff_cache.tgz"
    tar xzf "$ROOT/neff_cache.tgz" -C /tmp
fi
# neuronx-cc lives in the AMI's environment
echo "export PATH=$ROOT/venv/bin:$BASE/bin:/opt/aws/neuron/bin:\$PATH" >"$ROOT/env.sh"
echo "ready: source $ROOT/env.sh"
