#!/bin/bash
# Prepare a Trainium machine (Neuron deep learning AMI): environment, code, images.
# Usage: bash setup_neuron.sh /data   (a folder with at least 60 GB free)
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
    # see the packages of the AMI's environment, torch-neuronx included
    SITE=$("$BASE/bin/python" -c "import site; print(site.getsitepackages()[0])")
    echo "$SITE" >"$("$ROOT/venv/bin/python" -c "import site; print(site.getsitepackages()[0])")/ami.pth"
fi
TORCH=$("$ROOT/venv/bin/python" -c "import torch; print(torch.__version__.split('+')[0])")
"$ROOT/venv/bin/pip" install -q -e "$REPO" "torch==$TORCH" pyarrow
"$ROOT/venv/bin/python" - <<PY
import torch, torch_neuronx
assert torch.__version__.startswith("$TORCH"), torch.__version__
print("torch", torch.__version__, "torch_neuronx", torch_neuronx.__version__)
PY

if [ ! -f "$ROOT/in100/validation.npz" ]; then
    { for i in $(seq -f '%05g' 0 16); do echo "train-$i-of-00017.parquet"; done
      echo validation-00000-of-00001.parquet; } |
        xargs -P 6 -I{} curl -sfL --retry 5 -C - -o "$ROOT/parquet/{}" "$URL/{}"
    "$ROOT/venv/bin/python" "$HERE/data.py" --parquet "$ROOT/parquet" \
        --out "$ROOT/in100" --workers "$(nproc)"
fi
echo "ready: export PATH=$ROOT/venv/bin:/opt/aws/neuron/bin:\$PATH"
